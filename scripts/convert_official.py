"""在隔离环境将受信任的官方 checkpoint 转换为 YOLO-HF 模型包。"""

from collections.abc import Iterable
import hashlib
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from typing import Annotated
from urllib.request import urlopen

from huggingface_hub import hf_hub_download
from safetensors.torch import save_file
import torch
from torch import nn
import typer

from convert_mobileclip import convert_mobileclip
from yolo_hf.models import ARCHITECTURES, blocks, yolov10

MANIFEST = Path(__file__).with_name("official_weights.json")
app = typer.Typer()


def checked_asset(source: dict, name: str, cache: Path) -> tuple[Path, dict]:
    expected = source["sha256"][name]
    revision = source["revision"]
    if "repo" in source:
        uri = f"https://huggingface.co/{source['repo']}/resolve/{revision}/{name}"
    else:
        uri = f"{source['release_url']}/{name}"
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / name
    if not path.is_file():
        if "repo" in source:
            hf_hub_download(source["repo"], name, revision=revision, local_dir=cache)
        else:
            with TemporaryDirectory(dir=cache) as temporary:
                partial = Path(temporary) / name
                with urlopen(uri, timeout=90) as response, partial.open("wb") as output:
                    shutil.copyfileobj(response, output)
                verify_digest(partial, expected)
                partial.replace(path)
    verify_digest(path, expected)
    return path, {
        "url": uri, "revision": revision, "sha256": expected, "license": source.get("license", "AGPL-3.0"),
    }


def verify_digest(path: Path, expected: str) -> None:
    digest = hashlib.sha256()
    with path.open("rb") as data:
        for chunk in iter(lambda: data.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")


# 权重名称只在离线转换边界解释。每个叶子模块都按名称和形状严格校验。
MODULE_KEYS = {
    blocks.ConvNormAct: {"conv": "conv", "norm": "bn"},
    blocks.Bottleneck: {"reduce": "cv1", "expand": "cv2"},
    blocks.C3k: {"transform": "cv1", "bypass": "cv2", "blocks": "m", "merge": "cv3"},
    blocks.SplitFusion: {"split": "cv1", "blocks": "m", "merge": "cv2"},
    blocks.SpatialPyramidPooling: {"reduce": "cv1", "merge": "cv2"},
    blocks.SpatialAttention: {"qkv": "qkv", "position": "pe", "project": "proj"},
    blocks.AttentionBlock: {"attention": "attn", "feed_forward": "ffn"},
    yolov10.SeparableDownsample: {"project": "cv1", "downsample": "cv2"},
    yolov10.MultiKernelDepthwise: {"large": "conv", "small": "conv1"},
    yolov10.CompactInvertedBottleneck: {"transform": "cv1"},
    blocks.PartialAttention: {"split": "cv1", "blocks": "m", "merge": "cv2"},
}


def copy_parameters(target: nn.Module, source: nn.Module) -> None:
    aliases = MODULE_KEYS.get(type(target))
    if isinstance(target, blocks.PartialAttention) and type(source).__name__ == "PSA":
        copy_parameters(target.split, source.cv1)
        copy_parameters(target.blocks[0], source)
        copy_parameters(target.merge, source.cv2)
    elif aliases is not None:
        for target_name, source_name in aliases.items():
            copy_parameters(target.get_submodule(target_name), source.get_submodule(source_name))
    elif isinstance(target, (nn.Sequential, nn.ModuleList)):
        for target_layer, source_layer in zip(target, source, strict=True):
            copy_parameters(target_layer, source_layer)
    else:
        target.load_state_dict(source.state_dict(), strict=True)


def copy_backbone_stages(target: nn.Module, source: nn.Sequential, count: int) -> None:
    target_stages: Iterable[nn.Module] = (target.stem, target.stage3, target.stage4, target.stage5)
    layers = [layer for stage in target_stages for layer in stage]
    for target_layer, source_layer in zip(layers, source[:count], strict=True):
        copy_parameters(target_layer, source_layer)


def copy_neck(target: blocks.PathAggregation, source: nn.Sequential, indices: tuple[int, ...]) -> None:
    layers = (target.top_middle, target.top_high, target.down_high, target.bottom_middle,
              target.down_middle, target.bottom_low)
    for layer, index in zip(layers, indices, strict=True):
        copy_parameters(layer, source[index])


def copy_visual_parameters(target: nn.Module, reference: nn.Module, architecture: str) -> None:
    source = reference.model
    if architecture == "yolov8":
        copy_backbone_stages(target.backbone, source, 10)
        copy_neck(target.neck, source, (12, 15, 16, 18, 19, 21))
    else:
        copy_backbone_stages(target.backbone, source, 11)
        copy_neck(target.neck, source, (13, 16, 17, 19, 20, 22))
    head = source[-1]
    if ARCHITECTURES[architecture].text_prompts:
        copy_parameters(target.similarity, head.one2one_cv4)
        copy_parameters(target.prompt_projection.gate, head.reprta.m.w12)
        copy_parameters(target.prompt_projection.project, head.reprta.m.w3)
    if ARCHITECTURES[architecture].one_to_one:
        copy_parameters(target.head.box_towers, head.one2one_cv2)
        copy_parameters(target.head.class_towers, head.one2one_cv3)
    else:
        copy_parameters(target.head.box_towers, head.cv2)
        copy_parameters(target.head.class_towers, head.cv3)


def write_bundle(
    directory: Path, model: nn.Module, config: dict, extra: dict[str, Path] | None = None,
) -> None:
    if directory.exists():
        raise FileExistsError(f"Model bundle already exists: {directory}")
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory.parent) as temporary:
        bundle = Path(temporary) / directory.name
        bundle.mkdir()
        # 官方模型以半精度保存。保留原始参数精度，加载时再由 Runtime 选择设备精度。
        tensors = {name: value.contiguous() for name, value in model.state_dict().items()}
        weights = bundle / "model.safetensors"
        save_file(tensors, weights, metadata={"format": "pt"})
        weights.chmod(0o644)
        (bundle / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        for name, path in (extra or {}).items():
            try:
                os.link(path, bundle / name)
            except OSError:
                shutil.copyfile(path, bundle / name)
        bundle.rename(directory)


def get_official_checkpoint(architecture: str, variant: str, cache: Path) -> tuple[Path, dict]:
    source = json.loads(MANIFEST.read_text(encoding="utf-8"))[architecture]
    suffix = "-seg.pt" if ARCHITECTURES[architecture].text_prompts else ".pt"
    return checked_asset(source, f"{architecture}{variant}{suffix}", cache)


def get_text_assets(cache: Path) -> tuple[Path, dict]:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    checkpoint, provenance = checked_asset(manifest["yoloe-26"], "mobileclip2_b.ts", cache)
    vocab, vocab_provenance = checked_asset(manifest["clip-bpe"], "bpe_simple_vocab_16e6.txt.gz", cache)
    converted = cache / f"mobileclip2-b-{provenance['sha256'][:12]}"
    convert_mobileclip(checkpoint, vocab, converted)
    return converted, {"encoder": provenance, "tokenizer": vocab_provenance}


def load_reference(path: Path) -> nn.Module:
    from ultralytics.nn.tasks import load_checkpoint

    reference, _ = load_checkpoint(path, device=torch.device("cpu"), fuse=False)
    return reference.eval()


@app.command()
def convert(
    architecture: Annotated[str, typer.Argument()],
    variant: Annotated[str, typer.Argument()],
    cache: Annotated[Path, typer.Option()] = Path("data-bin/checkpoints"),
    output: Annotated[Path, typer.Option()] = Path("data-bin/models"),
) -> None:
    """下载、校验并转换指定官方模型，或使用 all 转换指定家族的全部尺寸。"""
    if architecture not in ARCHITECTURES:
        raise typer.BadParameter(f"Unknown architecture: {architecture}")
    specification = ARCHITECTURES[architecture]
    variants = specification.variants if variant == "all" else (variant,)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    extras = {}
    text_source = {}
    if specification.text_prompts:
        text_directory, text_source = get_text_assets(cache)
        extras = {name: text_directory / name for name in ("text_encoder.safetensors", "tokenizer.json")}
    for size in variants:
        if size not in specification.variants:
            raise typer.BadParameter(f"Unsupported variant: {size}")
        path, provenance = get_official_checkpoint(architecture, size, cache)
        reference = load_reference(path)
        labels = [] if specification.text_prompts else [
            reference.names[index] for index in range(len(reference.names))
        ]
        model = specification.instantiate(specification.variants[size], classes=len(labels)).eval()
        copy_visual_parameters(model, reference, architecture)
        destination = output / path.stem.removesuffix("-seg")
        config = {
            "format_version": 1,
            "architecture": architecture,
            "variant": size,
            "labels": labels,
            "source": provenance,
            "mapping_version": 1,
        }
        if text_source:
            config["text_source"] = text_source
        write_bundle(destination, model.half(), config, extra=extras)
        typer.echo(destination)


if __name__ == "__main__":
    app()

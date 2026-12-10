"""本地与 Hugging Face 模型包使用同一份配置与权重布局。"""

from dataclasses import dataclass
import json
from pathlib import Path

from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from torch import nn

from .model_code import load_model_class
from .models import ARCHITECTURES, Architecture


@dataclass(frozen=True)
class ModelConfig:
    architecture: str
    variant: str
    labels: tuple[str, ...]
    remote_model: str | None = None

    @property
    def specification(self) -> Architecture:
        return ARCHITECTURES[self.architecture]

    @classmethod
    def load(cls, directory: Path) -> "ModelConfig":
        with (directory / "config.json").open(encoding="utf-8") as config_file:
            config = json.load(config_file)
        if not isinstance(config, dict) or config.get("format_version") != 1:
            raise ValueError("Expected model config format_version 1")
        key = config.get("architecture")
        if not isinstance(key, str) or key not in ARCHITECTURES:
            raise ValueError(f"Unknown architecture: {key!r}")
        auto_map = config.get("auto_map", {})
        if not isinstance(auto_map, dict):
            raise ValueError("auto_map must be an object")
        remote_model = auto_map.get("YoloHFModel")
        if "YoloHFModel" in auto_map and (not isinstance(remote_model, str) or not remote_model):
            raise ValueError("auto_map.YoloHFModel must name a Python module and class")
        variant = config.get("variant")
        specification = ARCHITECTURES[key]
        if not isinstance(variant, str) or not variant.strip() or (
            remote_model is None and variant not in specification.variants
        ):
            raise ValueError(f"Unsupported {key} variant: {variant!r}")
        labels = config.get("labels")
        if not isinstance(labels, list) or not all(isinstance(label, str) and label for label in labels):
            raise ValueError("labels must contain non-empty strings")
        if not labels and not specification.text_prompts:
            raise ValueError("A closed-set model requires labels")
        return cls(key, variant, tuple(labels), remote_model)


def resolve_bundle(
    source: str | Path, *, revision: str | None, local_files_only: bool, trust_remote_code: bool = False,
) -> Path:
    local = Path(source).expanduser()
    if local.is_dir():
        if revision is not None:
            raise ValueError("revision is only available for Hub repositories")
        return local
    if isinstance(source, Path) or local.is_absolute() or source.startswith("."):
        raise FileNotFoundError(f"Model directory does not exist: {local}")
    files = ["config.json", "model.safetensors", "text_encoder.safetensors", "tokenizer.json"]
    if trust_remote_code:
        files.append("*.py")
    return Path(snapshot_download(
        source, revision=revision, local_files_only=local_files_only,
        allow_patterns=files,
    ))


def load_model(directory: Path, config: ModelConfig, *, trust_remote_code: bool = False) -> nn.Module:
    specification = config.specification
    if config.remote_model is None:
        model_class = specification.variants[config.variant]
    else:
        if not trust_remote_code:
            raise ValueError("This model bundle requires trust_remote_code=True to load its Python model")
        model_class = load_model_class(directory, config.remote_model, specification.base_model)
    model = specification.instantiate(model_class, classes=len(config.labels))
    model.load_state_dict(load_file(directory / "model.safetensors"), strict=True)
    return model.eval()

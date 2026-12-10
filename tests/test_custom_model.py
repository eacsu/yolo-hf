import json
from pathlib import Path
from textwrap import dedent

import numpy as np
import pytest
from safetensors.torch import save_file
import torch

from yolo_hf import Detector
from yolo_hf.models.blocks import Bottleneck
from yolo_hf.models.yolo26 import Yolo26


def write_bundle(directory: Path, *, width: float = 0.125) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(json.dumps({
        "format_version": 1,
        "architecture": "yolo26",
        "variant": "custom",
        "labels": ["person"],
        "auto_map": {"YoloHFModel": "modeling.CustomModel"},
    }), encoding="utf-8")
    (directory / "modeling.py").write_text(dedent("""\
        from pathlib import Path

        from yolo_hf.models.blocks import Bottleneck
        from yolo_hf.models.yolo26 import Yolo26
        from .settings import WIDTH

        Path(__file__).with_suffix(".loaded").touch()


        class CustomModel(Yolo26):
            def __init__(self, classes):
                super().__init__(
                    classes=classes, width=WIDTH, max_channels=1024, repeats=1, shallow_block=Bottleneck,
                )
        """), encoding="utf-8")
    (directory / "settings.py").write_text(f"WIDTH = {width}\n", encoding="utf-8")
    save_file(Yolo26(
        classes=1, width=width, max_channels=1024, repeats=1, shallow_block=Bottleneck,
    ).state_dict(), directory / "model.safetensors")


def test_custom_model_requires_explicit_trust(tmp_path):
    write_bundle(tmp_path)
    marker = tmp_path / "modeling.loaded"
    with pytest.raises(ValueError, match="trust_remote_code=True"):
        Detector.from_pretrained(tmp_path, image_size=64)
    assert not marker.exists()

    detector = Detector.from_pretrained(tmp_path, image_size=64, trust_remote_code=True)
    assert marker.is_file()
    assert isinstance(detector.runtime.model, Yolo26)
    assert detector.runtime.model.width == 0.125
    assert detector.runtime.model.backbone.stem[0].conv.out_channels == 8
    assert detector.predict(np.zeros((64, 64, 3), np.uint8), confidence=1.0) == []


def test_offline_hub_code_and_helpers_come_from_the_selected_snapshot(tmp_path, monkeypatch):
    from huggingface_hub import constants

    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path))
    revisions = ("a" * 40, "b" * 40)
    for revision, width in zip(revisions, (0.125, 0.25), strict=True):
        write_bundle(tmp_path / "models--fixture--custom" / "snapshots" / revision, width=width)
    write_bundle(tmp_path / "models--other--custom" / "snapshots" / revisions[0], width=0.375)
    models = [
        Detector.from_pretrained(
            repo_id, revision=revision, image_size=64, local_files_only=True, trust_remote_code=True,
        ).runtime.model
        for repo_id, revision in (
            ("fixture/custom", revisions[0]), ("fixture/custom", revisions[1]), ("other/custom", revisions[0]),
        )
    ]
    assert [model.width for model in models] == [0.125, 0.25, 0.375]
    assert [model.backbone.stem[0].conv.out_channels for model in models] == [8, 16, 24]
    assert len({type(model).__module__ for model in models}) == 3


def test_custom_model_must_extend_the_declared_family(tmp_path):
    write_bundle(tmp_path)
    (tmp_path / "modeling.py").write_text(
        "from yolo_hf.models.yolo11 import Yolo11N as CustomModel\n", encoding="utf-8",
    )
    with pytest.raises(ValueError, match="subclass of Yolo26"):
        Detector.from_pretrained(tmp_path, trust_remote_code=True)


def test_custom_model_weights_are_loaded_strictly(tmp_path):
    write_bundle(tmp_path)
    save_file({"different.weight": torch.zeros(1)}, tmp_path / "model.safetensors")
    with pytest.raises(RuntimeError, match="Missing key"):
        Detector.from_pretrained(tmp_path, trust_remote_code=True)


def test_builtin_fold_bn_profile_is_unavailable_for_custom_models(tmp_path):
    write_bundle(tmp_path)
    config_path = tmp_path / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["variant"] = "n"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="no validated profile for a custom model"):
        Detector.from_pretrained(tmp_path, trust_remote_code=True, forward_optimization="fold-bn")
    assert not (tmp_path / "modeling.loaded").exists()

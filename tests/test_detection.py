import json

import numpy as np
import pytest
from safetensors.torch import save_file
import torch

from yolo_hf import Detector
from yolo_hf.models.yolo26 import Yolo26N
from yolo_hf.processing import letterbox


def test_letterbox_restores_original_coordinates():
    pixels, transform = letterbox(np.full((240, 320, 3), 255, dtype=np.uint8), 320)
    assert pixels.shape == (1, 3, 320, 320)
    assert pixels[0, 0, 0, 0].item() == pytest.approx(114 / 255)
    assert pixels[0, 0, 40, 0].item() == 1
    torch.testing.assert_close(
        transform.restore(torch.tensor([[2, 43, 10, 49], [-2, -4, 360, 320]])),
        torch.tensor([[2.0, 3.0, 10.0, 9.0], [0.0, 0.0, 320.0, 240.0]]),
    )


def test_local_bundle_strict_loading(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({
        "format_version": 1, "architecture": "yolo26", "variant": "n", "labels": ["person"],
    }))
    state = Yolo26N(classes=1).state_dict()
    save_file(state, tmp_path / "model.safetensors")
    detector = Detector.from_pretrained(tmp_path, image_size=64)
    assert type(detector.runtime.model) is Yolo26N
    assert detector.predict(np.zeros((32, 64, 3), np.uint8), confidence=1.0, classes=["person"]) == []
    with pytest.raises(ValueError, match="Unknown class selection"):
        detector.predict(np.zeros((32, 64, 3), np.uint8), classes=["bus"])
    state.pop(next(iter(state)))
    save_file(state, tmp_path / "model.safetensors")
    with pytest.raises(RuntimeError, match="Missing key"):
        Detector.from_pretrained(tmp_path)


def test_compiled_runner_uses_eager_for_unmatched_shape(monkeypatch, caplog):
    from yolo_hf.runner import Runner, RunnerMode

    model = torch.nn.Identity()
    calls = []

    def fake_compile(module, **kwargs):
        assert module is model and kwargs["fullgraph"] and kwargs["dynamic"] is False

        def compiled(value):
            calls.append(value.shape)
            return value + 1

        return compiled

    monkeypatch.setattr(torch, "compile", fake_compile)
    with caplog.at_level("INFO", logger="yolo_hf.runtime.runner"):
        small = torch.zeros((1, 3, 32, 32))
        large = torch.zeros((1, 3, 64, 64))
        runner = Runner(model, RunnerMode.COMPILE, small)
        assert torch.equal(runner(small), torch.ones_like(small))
        assert torch.equal(runner(large), large)
    assert len(calls) == 4
    assert (runner.hits, runner.fallbacks) == (1, 1)
    assert "outside the compiled profile" in caplog.text


def test_hub_snapshot_can_run_offline(tmp_path, monkeypatch):
    from huggingface_hub import constants

    revision = "a" * 40
    bundle = tmp_path / "models--fixture--yolo26n" / "snapshots" / revision
    bundle.mkdir(parents=True)
    (bundle / "config.json").write_text(json.dumps({
        "format_version": 1, "architecture": "yolo26", "variant": "n", "labels": ["person"],
    }))
    save_file(Yolo26N(classes=1).state_dict(), bundle / "model.safetensors")
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path))
    detector = Detector.from_pretrained("fixture/yolo26n", revision=revision, local_files_only=True, image_size=64)
    assert detector.config.labels == ("person",)
    assert detector.predict(np.zeros((64, 64, 3), np.uint8), confidence=1.0) == []


def test_bfloat16_requires_cuda_before_loading_weights(tmp_path):
    with pytest.raises(ValueError, match="CPU requires float32"):
        Detector.from_pretrained(tmp_path, dtype=torch.bfloat16)

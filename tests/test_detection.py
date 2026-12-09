import json

import numpy as np
import pytest
from safetensors.torch import save_file
import torch

from yolo_hf import Detector
from yolo_hf.models.yolo26 import Yolo26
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
    state = Yolo26("n", 1).state_dict()
    save_file(state, tmp_path / "model.safetensors")
    detector = Detector.from_pretrained(tmp_path, image_size=64)
    assert detector.predict(np.zeros((32, 64, 3), np.uint8), confidence=1.0, classes=["person"]) == []
    with pytest.raises(ValueError, match="Unknown class selection"):
        detector.predict(np.zeros((32, 64, 3), np.uint8), classes=["bus"])
    state.pop(next(iter(state)))
    save_file(state, tmp_path / "model.safetensors")
    with pytest.raises(RuntimeError, match="Missing key"):
        Detector.from_pretrained(tmp_path)

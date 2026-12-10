import numpy as np
import pytest
import torch

from yolo_hf import Detector
from yolo_hf.runtime.image import letterbox, rgb_tensor


def test_triton_preprocess_requires_cuda_before_loading_weights(tmp_path):
    with pytest.raises(ValueError, match="Triton preprocessing requires CUDA"):
        Detector.from_pretrained(tmp_path, preprocess="triton")


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_triton_letterbox_preserves_layout_and_pixel_scale(dtype):
    if (
        torch.version.cuda is None or not torch.cuda.is_available()
        or torch.cuda.get_device_capability()[0] < 8
    ):
        pytest.skip("requires NVIDIA CUDA compute capability >= 8.0")
    pytest.importorskip("triton")
    from yolo_hf.runtime.triton_letterbox import letterbox_cuda

    device = torch.device("cuda", torch.cuda.current_device())
    rng = np.random.default_rng(12)
    for height, width, size in [(1, 9, 32), (64, 64, 64), (389, 201, 640), (1080, 1920, 640)]:
        image = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)[:, ::-1]
        expected, transform = letterbox(image, size)
        actual, actual_transform = letterbox_cuda(rgb_tensor(image), size, device, dtype)

        assert actual.shape == (1, 3, size, size)
        assert actual.dtype == dtype
        assert actual.is_contiguous(memory_format=torch.channels_last)
        assert actual_transform == transform
        expected = expected.to(dtype).float()
        # 在双线性插值的半整数边界上，CPU 和 GPU 可能相差一个 uint8 色阶。
        tolerance = 1 / 255 + (torch.finfo(dtype).eps if dtype != torch.float32 else 1e-7)
        torch.testing.assert_close(actual.cpu().float(), expected, atol=tolerance, rtol=0)

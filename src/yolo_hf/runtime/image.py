"""RGB 输入、letterbox 几何与 Torch 参考前处理。"""

from dataclasses import dataclass
from enum import Enum

from einops import rearrange
import numpy as np
from PIL import Image
import torch
from torch import Tensor
from torch.nn import functional as F


class PreprocessMode(str, Enum):
    TORCH = "torch"
    TRITON = "triton"


@dataclass(frozen=True)
class Letterbox:
    width: int
    height: int
    scale: float
    left: int
    top: int

    def restore(self, boxes: Tensor) -> Tensor:
        offset = boxes.new_tensor((self.left, self.top, self.left, self.top))
        limits = boxes.new_tensor((self.width, self.height, self.width, self.height))
        return ((boxes - offset) / self.scale).clamp_min(0).minimum(limits)


def validate_size(size: int) -> None:
    if not isinstance(size, int) or isinstance(size, bool) or size < 32 or size % 32:
        raise ValueError("image_size must be a positive multiple of 32")


def rgb_tensor(image: Image.Image | np.ndarray) -> Tensor:
    if isinstance(image, Image.Image):
        image = np.array(image.convert("RGB"))
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
        raise ValueError("Expected a PIL image or HWC RGB uint8 array")
    if not image.shape[0] or not image.shape[1]:
        raise ValueError("Image dimensions must be positive")
    if not image.flags.writeable or any(stride < 0 for stride in image.strides):
        image = image.copy()
    return torch.from_numpy(image)


def letterbox_layout(width: int, height: int, size: int) -> tuple[tuple[int, int], Letterbox]:
    scale = min(size / width, size / height)
    scaled_width = max(1, round(width * scale))
    scaled_height = max(1, round(height * scale))
    left = (size - scaled_width) // 2
    top = (size - scaled_height) // 2

    return (scaled_height, scaled_width), Letterbox(width, height, scale, left, top)


def letterbox(image: Image.Image | np.ndarray, size: int) -> tuple[Tensor, Letterbox]:
    pixels = rgb_tensor(image)
    height, width, _ = pixels.shape
    (scaled_height, scaled_width), transform = letterbox_layout(width, height, size)
    pixels = rearrange(pixels, "height width channels -> 1 channels height width").float()
    if (scaled_height, scaled_width) != (height, width):
        pixels = F.interpolate(pixels, (scaled_height, scaled_width), mode="bilinear", align_corners=False).round()
    left, top = transform.left, transform.top
    padding = (left, size - scaled_width - left, top, size - scaled_height - top)
    return F.pad(pixels, padding, value=114) / 255.0, transform

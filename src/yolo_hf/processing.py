"""图像变换和检测框解码。"""

from dataclasses import dataclass

from einops import rearrange
import numpy as np
from PIL import Image
import torch
from torch import Tensor
from torch.nn import functional as F
from torchvision.ops import batched_nms

STRIDES = (8, 16, 32)
MAX_DETECTIONS = 300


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


def letterbox(image: Image.Image | np.ndarray, size: int) -> tuple[Tensor, Letterbox]:
    if isinstance(image, Image.Image):
        image = np.array(image.convert("RGB"))
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
        raise ValueError("Expected a PIL image or HWC RGB uint8 array")
    height, width, _ = image.shape
    if not height or not width:
        raise ValueError("Image dimensions must be positive")
    scale = min(size / width, size / height)
    scaled_width = max(1, round(width * scale))
    scaled_height = max(1, round(height * scale))
    left = (size - scaled_width) // 2
    top = (size - scaled_height) // 2

    pixels = torch.from_numpy(image.copy() if not image.flags.writeable or any(s < 0 for s in image.strides) else image)
    pixels = rearrange(pixels, "height width channels -> 1 channels height width").float()
    if (scaled_height, scaled_width) != (height, width):
        pixels = F.interpolate(pixels, (scaled_height, scaled_width), mode="bilinear", align_corners=False).round()
    padding = (left, size - scaled_width - left, top, size - scaled_height - top)
    return F.pad(pixels, padding, value=114) / 255.0, Letterbox(width, height, scale, left, top)


def _decode_level(boxes: Tensor, stride: int, bins: int) -> Tensor:
    height, width = boxes.shape[-2:]
    if bins > 1:
        # DFL predicts a distribution for each of the four distances.
        distribution = rearrange(boxes, "batch (edges bins) height width -> batch height width edges bins", edges=4)
        positions = torch.arange(bins, device=boxes.device, dtype=boxes.dtype)
        distances = (distribution.softmax(dim=-1) * positions).sum(dim=-1)
    else:
        distances = rearrange(boxes, "batch edges height width -> batch height width edges")

    grid_y, grid_x = torch.meshgrid(
        torch.arange(height, device=boxes.device, dtype=boxes.dtype),
        torch.arange(width, device=boxes.device, dtype=boxes.dtype),
        indexing="ij",
    )
    centers = torch.stack((grid_x, grid_y), dim=-1) + 0.5
    upper_left, lower_right = distances.chunk(2, dim=-1)
    decoded = torch.cat((centers - upper_left, centers + lower_right), dim=-1) * stride
    return rearrange(decoded, "batch height width edges -> batch (height width) edges")


def decode_predictions(
    predictions: tuple[tuple[Tensor, ...], tuple[Tensor, ...]], *, bins: int,
) -> tuple[Tensor, Tensor]:
    box_maps, class_maps = predictions
    boxes = torch.cat([_decode_level(level.float(), stride, bins) for level, stride in zip(box_maps, STRIDES)], dim=1)
    scores = torch.cat([level.flatten(2).transpose(1, 2) for level in class_maps], dim=1).float().sigmoid()
    return boxes, scores


def select_detections(
    boxes: Tensor, scores: Tensor, *, one_to_one: bool, confidence: float,
    class_ids: tuple[int, ...], iou: float = 0.7,
) -> tuple[Tensor, Tensor, Tensor]:
    """按官方 one-to-one top-k 或类别感知 NMS 选择单图候选。"""
    if one_to_one:
        count = min(MAX_DETECTIONS, len(boxes))
        candidates = scores.amax(dim=-1).topk(count).indices
        values, flattened = scores[candidates].flatten().topk(count)
        classes = flattened % scores.shape[-1]
        boxes = boxes[candidates[flattened // scores.shape[-1]]]
        keep = values > confidence
    else:
        values, classes = scores.max(dim=-1)
        keep = values > confidence
    if class_ids:
        allowed = classes.new_tensor(class_ids)
        keep = keep & torch.isin(classes, allowed)
    boxes, values, classes = boxes[keep], values[keep], classes[keep]
    if not one_to_one and len(boxes):
        indices = batched_nms(boxes, values, classes, iou)[:MAX_DETECTIONS]
        boxes, values, classes = boxes[indices], values[indices], classes[indices]
    return boxes, values, classes

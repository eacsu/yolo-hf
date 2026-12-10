"""图像变换和检测框解码。"""

from einops import rearrange
import torch
from torch import Tensor
from torchvision.ops import batched_nms

from .runtime.image import Letterbox as Letterbox, letterbox as letterbox, validate_size as validate_size

STRIDES = (8, 16, 32)
MAX_DETECTIONS = 300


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

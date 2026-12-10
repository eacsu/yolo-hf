# YOLO26n 的 FP16 与 BF16 实测

这组 A100 配置优先使用 FP16。完整检测 P50 为 **2.22 ms**，单路吞吐为 **463.0 FPS**。BF16 也加速，但在 0.25 阈值处改变人数的图像更多。

## 延迟与吞吐

2026-12-10，同一张 A100 PCIe 40 GB，PyTorch 2.8.0+cu128、Triton 3.4.0、驱动 595.71.05。固定 YOLO26n、640 × 640、batch 1、4 个 CPU 线程、Triton 前处理和 CUDA Graph。每种精度在独立进程预热 50 帧后采样 300 帧，共三轮。两张实拍图和一张空白图交替输入。完整检测从内存 RGB 开始，到返回检测结果。各轮均观察到 CUDA Graph 回放。

前三种精度关闭 TF32。另测启用 cuDNN TF32 的 FP32 路径，矩阵乘法 TF32 在全部测量中关闭。

| 精度 | 前向 P50（ms） | 完整检测 P50 / P95 / P99（ms） | 单路吞吐（FPS） |
| --- | ---: | ---: | ---: |
| FP32 | 3.04 | 3.98 / 4.09 / 4.23 | 254.3 |
| FP16 | 1.24 | 2.22 / 2.32 / 2.54 | 463.0 |
| BF16 | 1.32 | 2.28 / 2.42 / 2.45 | 448.9 |
| FP32 + cuDNN TF32 | 1.85 | 2.74 / 2.87 / 3.05 | 370.0 |

## 检测质量

从 COCO val2017 按图片 ID 排序，用 Python `random.Random(20261210).sample(images, 512)` 固定抽样。在同一批带标注图像上使用相同的 Triton 和 CUDA Graph 配置，关闭 TF32。使用 pycocotools 2.0.11，检测候选阈值为 0.001，COCO bbox AP 最大检测数为 100。图像来自 COCO 官方 S3 镜像，标注为 LibreYOLO/coco2017 固定 revision `eece4b1769db1b80a7f11b0272d5fcea06b8d427` 中的原版 val2017 标注。 [COCO 数据集](https://cocodataset.org/#download) · [标注镜像](https://huggingface.co/datasets/LibreYOLO/coco2017/blob/eece4b1769db1b80a7f11b0272d5fcea06b8d427/instances_val2017.json)

| 精度 | AP50–95 | AP50 | 人员 AP50–95 | 0.25 阈值下检测总数变化的图像 | 0.25 阈值下人数变化的图像 |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP32 | 40.50 | 54.43 | 53.75 | 0 / 512 | 0 / 512 |
| FP16 | 40.50 | 54.42 | 53.72 | 5 / 512 | 2 / 512 |
| BF16 | 40.47 | 54.31 | 53.68 | 78 / 512 | 30 / 512 |

同精度 eager 对照沿用框边 0.5 像素和置信度 0.002 的既有容差。两张实拍图和空白图的检查中，FP32 全通过，FP16 有 1 张超出容差，观察到 0.75 像素的框边差异，BF16 有 2 张超出容差，观察到 3.375 像素的框边差异。两张实拍图在两种低精度下的 Torch 与 Triton 前处理张量均逐元素相等。

## 复现

```bash
precision=float16
poetry run python scripts/benchmark.py data-bin/models/yolo26n data-bin/checkpoints/bus.jpg \
  data-bin/checkpoints/zidane.jpg --runner reduce-overhead --preprocess triton \
  --precision "$precision" --report-parity --output "outputs/precision/latency-$precision.json"

poetry run python -m pip install pycocotools==2.0.11
poetry run python scripts/evaluate_coco_precision.py data-bin/models/yolo26n \
  data-bin/coco-validation/subset512 data-bin/coco-validation/instances_subset512.json \
  --precision "$precision" --output "outputs/precision/coco-$precision.json"
```

速度和准确率原始数据保存在 `outputs/precision/`。实现提交为 `d162c14`。

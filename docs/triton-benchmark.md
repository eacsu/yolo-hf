# Triton 前处理实测

A100 上，YOLO26n 使用相同的 CUDA Graph runner。启用 Triton 后，完整检测 P50 从 **5.97 ms** 降至 **3.97 ms**，下降 **33.5%**。单路吞吐从 **165.8 FPS** 升至 **255.3 FPS**，提升 **53.9%**。

## 条件

2026-12-10，NVIDIA A100 PCIe 40 GB，驱动 595.71.05，PyTorch 2.8.0+cu128，Triton 3.4.0，FP32、640 × 640、batch 1，CPU 4 线程，关闭 TF32。输入轮换两张样图和一张空白图。前处理计时包括 RGB 数据上传，完整检测从内存中的 RGB 开始，到返回检测列表。

YOLO26n 每种实现使用三轮独立进程，交替运行，每轮预热 50 帧并采样 300 帧。两种实现均观察到 CUDA Graph 回放，前向 P50 分别为 3.019 ms 和 3.020 ms。YOLO11n 与 YOLOE-26n 使用 eager，每种实现预热 30 帧并采样 120 帧，作为额外的架构验证。

## 数据

| 模型 | Runner | 前处理 | 前处理 P50（ms） | 完整检测 P50 / P95 / P99（ms） | 单路 FPS |
| --- | --- | --- | ---: | ---: | ---: |
| yolo26n | reduce-overhead | torch | 1.896 | 5.97 / 6.61 / 7.25 | 165.8 |
| yolo26n | reduce-overhead | triton | 0.257 | 3.97 / 4.08 / 4.18 | 255.3 |
| yolo11n | eager | torch | 1.830 | 11.56 / 13.94 / 14.29 | 83.4 |
| yolo11n | eager | triton | 0.270 | 8.95 / 11.61 / 12.20 | 110.7 |
| yoloe-26n | eager | torch | 1.794 | 12.81 / 13.31 / 13.46 | 78.2 |
| yoloe-26n | eager | triton | 0.280 | 10.11 / 10.30 / 10.61 | 99.1 |

## 正确性和冷启动

- 同一输入的 FP32 检测框、类别和置信度通过既有对齐检查。YOLO26n 和 YOLOE-26n 额外在两张真实照片上验证了 CUDA FP16，结果逐项相等。合成图像的双线性插值在半整数取整处可相差一个 8 位色阶。
- A100 上以空 Triton 缓存首次执行 1920 × 1080 RGB 转 640 × 640 时，包括 JIT 在内用时约 0.89 s。服务在就绪前执行预热。
- 原版 YOLO26n 通过实际 TLS gRPC 单图和双向流冒烟检查。9 项测试在 CUDA 环境通过。

## 复现

使用 `scripts/benchmark.py` 的 `--preprocess` 选项。权重与样图见[项目说明](../README.md)。

```bash
for mode in torch triton; do
  poetry run python scripts/benchmark.py data-bin/models/yolo26n \
    data-bin/checkpoints/bus.jpg data-bin/checkpoints/zidane.jpg \
    --runner reduce-overhead --preprocess "$mode" --output "outputs/triton/$mode.json"
done
```

原始采样、显存和首次调用记录在 `outputs/triton/`。实现版本为 `5cd8221`。

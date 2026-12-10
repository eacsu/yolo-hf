# 五个 YOLO 架构的前向优化

`fold-bn` 在 YOLO26n、YOLO11n、YOLOv10n 和 YOLOE-26n 通过验收，完整检测 P50 降低 5.0% 至 7.5%。通过 `--forward-optimization fold-bn` 选择，默认值为 `off`。选项适用于 A100 PCIe 40 GB 上的 FP16、640 × 640、`reduce-overhead` 与 Triton 前处理配置。

## 实验设置

2026-12-10，对照官方权重转换的五个 n 型模型。延迟在同一张 NVIDIA A100 PCIe 40 GB 上交替测量，COCO 评估和初始热点采样使用另一张同型号的卡。使用驱动 595.71.05、PyTorch 2.8.0+cu128、Triton 3.4.0、FP16、640 × 640、batch 1、channels-last、4 个 CPU 线程、Triton 图像前处理和 Inductor CUDA Graph，关闭 TF32。

- `off` 使用当前的卷积、BatchNorm 与 SiLU 前向。
- `fold-bn` 先在 FP32 下把 eval 模式的 BatchNorm 合入卷积，再移动到 GPU 并转换到 FP16。原模型用于静态 profile 之外的 eager 回退。
- `triton` 在折叠基础上，替换通过局部数值对照并快至少 5% 的部分 1 × 1 卷积和 SiLU。使用 FP32 累加，中间按 FP16 舍入，再完成 SiLU。1 × 1 的空间分辨率候选从 80 × 80 起测。

同一进程交替运行各候选，每个候选三轮。每轮预热 50 帧，测量 300 帧前向和 300 帧完整检测。前向使用 CUDA event。完整检测从内存中的 RGB 到返回检测列表，轮换 `bus.jpg`、`zidane.jpg` 和一张空白图。单路 FPS 取完整检测平均时间的倒数。

性能门槛为前向 P50 至少下降 5%，完整检测 P50 至少下降 3%，完整检测 P95 的回退最多 3%。手写 Triton 还须比折叠路径节省至少 3% 的完整检测 P50。

## 热点定位

CUDA profiler 按 kernel 名称归类。表中是基线采样的 CUDA kernel 时间占比，时间之和包含采样扰动。卷积的形状和调用位置通过 eager hook 记录，供后续算子测试选型使用。

| 模型 | CUDA kernel 总计（μs/帧） | 常规卷积 | GEMM | Inductor 生成的 Triton | Depthwise | 注意力 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLO26n | 1719.4 | 30.5% | 23.5% | 31.2% | 3.4% | 4.8% |
| YOLO11n | 1517.4 | 32.6% | 22.7% | 31.7% | 3.4% | 2.7% |
| YOLOv8n | 1263.9 | 48.6% | 15.5% | 29.4% | 0.0% | 0.0% |
| YOLOv10n | 1433.0 | 28.4% | 22.5% | 31.7% | 8.5% | 2.8% |
| YOLOE-26n | 1736.7 | 30.5% | 24.1% | 30.7% | 3.3% | 4.8% |

卷积和 GEMM 合计占 51% 至 64%。YOLO26n 和 YOLOE-26n 的注意力 kernel 各约 83 μs。Depthwise 占比最高的 YOLOv10n 在折叠后为 9.1%，低于 10% 的手写 depthwise kernel 试验门槛。

YOLO26n 的 80 × 80、64 输入通道、64 输出通道形状，折叠后的 Torch 算子用时 18.86 μs，手写 Triton 用时 6.79 μs。这个对照使用单个算子及 CUDA Graph，完整模型比较同样经 Inductor 编译的两条路径。

## 延迟与吞吐

YOLOv8n 折叠后前向 P50 下降 10.5%，完整检测 P50 下降 2.7%，未达到完整检测门槛。手写 1 × 1 在五个完整模型中相对折叠的额外 P50 收益均低于 3%。实现在 `models/blocks/triton_pointwise.py`，由基准脚本显式选择。YOLO26n 复测使用首轮选出的九层配置，两轮相对折叠分别节省 1.3% 和 0.2%。表中使用复测结果。

每条路径都观察到了 CUDA Graph 回放。回放采样确认每帧执行了表中所列的手写 kernel 次数。

| 模型 | 路径 | 前向 P50（ms） | 完整检测 P50 / P95 / P99（ms） | 单路 FPS | P50 较 off 节省 | P50 较折叠节省 | 手写 kernel 次数/帧 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLO26n | off | 1.244 | 2.271 / 2.419 / 2.531 | 452.0 | — | — | 0 |
| YOLO26n | fold-bn | 1.098 | 2.100 / 2.182 / 2.263 | 492.2 | +7.5% | — | 0 |
| YOLO26n | triton | 1.093 | 2.096 / 2.181 / 2.291 | 490.6 | +7.7% | +0.2% | 9 |
| YOLO11n | off | 1.091 | 2.200 / 2.247 / 2.310 | 491.7 | — | — | 0 |
| YOLO11n | fold-bn | 0.971 | 2.085 / 2.286 / 2.361 | 517.3 | +5.2% | — | 0 |
| YOLO11n | triton | 0.965 | 2.085 / 2.171 / 2.207 | 518.2 | +5.2% | +0.0% | 7 |
| YOLOv8n | off | 0.925 | 2.133 / 2.270 / 2.733 | 505.5 | — | — | 0 |
| YOLOv8n | fold-bn | 0.828 | 2.076 / 2.339 / 2.727 | 518.5 | +2.7% | — | 0 |
| YOLOv8n | triton | 0.822 | 2.105 / 2.330 / 2.581 | 513.9 | +1.3% | -1.4% | 6 |
| YOLOv10n | off | 1.049 | 2.043 / 2.162 / 2.254 | 502.5 | — | — | 0 |
| YOLOv10n | fold-bn | 0.926 | 1.941 / 2.029 / 2.075 | 530.7 | +5.0% | — | 0 |
| YOLOv10n | triton | 0.917 | 1.950 / 2.025 / 2.089 | 528.6 | +4.6% | -0.4% | 8 |
| YOLOE-26n | off | 1.409 | 2.322 / 2.527 / 2.571 | 436.4 | — | — | 0 |
| YOLOE-26n | fold-bn | 1.272 | 2.190 / 2.294 / 2.408 | 467.9 | +5.7% | — | 0 |
| YOLOE-26n | triton | 1.268 | 2.172 / 2.271 / 2.326 | 472.3 | +6.5% | +0.8% | 9 |

## 检测质量

沿用精度对照中的 COCO 512 张固定抽样，候选置信度阈值 0.001，pycocotools 2.0.11，bbox AP 最大检测数为 100。闭集模型统计全部 COCO 类别。YOLOE 使用固定 `person` 和 `bus` 提示词，只评估两类。 [抽样方法](precision-benchmark.md#检测质量)

验收基准为各模型的 `off`。AP50–95 最多下降 0.10 个百分点，人员 AP 最多下降 0.20 个百分点，0.25 阈值处最多 5 张图发生人数变化。两张实拍图和一张空白图另做检测框与置信度对照。相同类别按最大 IoU 配对，IoU 须至少为 0.5。

各模型的 `off` 行列出 AP 实值，候选行列出相对基线的百分点变化。框误差取已配对检测中最大框边误差，置信度列取最大绝对误差，未匹配框按基线到候选列出。

| 模型 | 路径 | AP50–95 | 人员 AP50–95 | 人数变化（张/512） | 最大框误差（px） / 置信度误差 / 未匹配框 | 编译与预热（s） | 峰值显存（MiB） |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLO26n | off | 40.503 | 53.722 | 0 | — | 7.47 | 28.5 |
| YOLO26n | fold-bn | +0.007 | +0.002 | 4 | 1.000 / 0.0006 / 0→0 | 5.79 | 33.1 |
| YOLO26n | triton | +0.008 | +0.020 | 3 | 1.000 / 0.0006 / 0→0 | 6.19 | 33.2 |
| YOLO11n | off | 39.797 | 54.017 | 0 | — | 6.95 | 29.8 |
| YOLO11n | fold-bn | +0.027 | -0.035 | 2 | 0.238 / 0.0009 / 0→0 | 12.69 | 54.8 |
| YOLO11n | triton | +0.015 | -0.043 | 2 | 0.219 / 0.0019 / 0→0 | 13.58 | 54.9 |
| YOLOv8n | off | 38.803 | 53.279 | 0 | — | 4.57 | 30.8 |
| YOLOv8n | fold-bn | +0.002 | -0.026 | 1 | 0.098 / 0.0031 / 0→0 | 9.04 | 56.8 |
| YOLOv8n | triton | -0.036 | -0.001 | 2 | 0.143 / 0.0016 / 0→0 | 10.18 | 56.9 |
| YOLOv10n | off | 40.316 | 54.263 | 0 | — | 7.99 | 29.2 |
| YOLOv10n | fold-bn | +0.033 | +0.007 | 4 | 0.357 / 0.0006 / 0→0 | 13.63 | 53.6 |
| YOLOv10n | triton | -0.004 | +0.021 | 2 | 0.280 / 0.0006 / 0→0 | 14.88 | 53.7 |
| YOLOE-26n | off | 49.641 | 48.173 | 0 | — | 7.79 | 282.5 |
| YOLOE-26n | fold-bn | -0.041 | -0.006 | 5 | 0.500 / 0.0000 / 0→0 | 13.70 | 319.5 |
| YOLOE-26n | triton | -0.019 | -0.020 | 5 | 0.500 / 0.0000 / 0→0 | 15.22 | 319.6 |

编译与预热、峰值显存来自各路径单独运行 COCO 评估时的记录。显存统计在预热完成后重置，峰值使用推理期间 PyTorch 已分配显存。折叠路径为静态形状之外的请求保留原模型权重。

带 YOLO26n 官方权重的 TLS gRPC 服务通过 `Ready`、`Detect` 和 `StreamDetect` 检查。巴士样图的单图请求和三帧视频流均检测到 4 人，框和置信度一致。CUDA 环境下 15 项测试通过。

## 复现

命令以 YOLO26n 为例，其余模型更换 `model`。之前保存的候选层配置可以用 `--pointwise-plan` 回放。

```bash
model=yolo26n
target=outputs/forward
mkdir -p "$target"
poetry run python scripts/profile_forward.py "data-bin/models/$model" \
  --output "$target/profile-$model.json"

poetry run python scripts/benchmark_forward.py "data-bin/models/$model" \
  data-bin/checkpoints/bus.jpg data-bin/checkpoints/zidane.jpg --output "$target"

poetry run python -m pip install pycocotools==2.0.11
printf '{"pointwise": {}}\n' > "$target/fold-plan.json"
for mode in off fold-bn triton; do
  plan=()
  if [[ "$mode" == fold-bn ]]; then
    plan=(--forward-plan "$target/fold-plan.json")
  elif [[ "$mode" == triton ]]; then
    plan=(--forward-plan "$target/$model-plan.json")
  fi
  poetry run python scripts/evaluate_coco_precision.py "data-bin/models/$model" \
    data-bin/coco-validation/subset512 data-bin/coco-validation/instances_subset512.json \
    --precision float16 --output "$target/$model-$mode-coco.json" "${plan[@]}"
done
```

`outputs/forward/` 保留原始采样、形状、逐层配置、各图检测数量和 CUDA Graph 调用记录。

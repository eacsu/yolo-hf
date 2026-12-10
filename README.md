# YOLO-HF

基于 PyTorch 的 YOLO 推理库。模型包由 `config.json` 和 `model.safetensors` 组成，可从本地或 Hugging Face Hub 加载。

## 快速开始

```bash
poetry install
poetry run yolo-hf predict ./data-bin/models/yolo26n ./data-bin/checkpoints/bus.jpg --class person
```

```python
from PIL import Image
from yolo_hf import Detector

detector = Detector.from_pretrained("./data-bin/models/yolo26n")
with Image.open("image.jpg") as image:
    detections = detector.predict(image, classes=["person"])
```

检测框使用原图的像素坐标 `xyxy`。默认运行在 CPU 和 FP32。使用 `--device cuda:0` 选择 GPU，再用 `--precision float16` 或 `--precision bfloat16` 选择低精度。BF16 要求设备原生支持。YOLO26n 的延迟、吞吐和 COCO 抽样评估见[精度实测](docs/precision-benchmark.md)。

## 官方变体与自定义模型

直接构建 PyTorch 模型时，可使用各家族的固定子类，例如 `from yolo_hf.models.yolo26 import Yolo26N` 和 `Yolo26N(classes=80)`。子类在构造时传入结构参数，父类将它们保存到模型实例上，例如 `model.width`。自定义项目可以在自己的模型仓库中继承父类，也可以用显式参数直接构造父类。

例如，在模型仓库的 `modeling.py` 中定义宽度不同的 YOLO26 变体。

```python
from yolo_hf.models.blocks import Bottleneck
from yolo_hf.models.yolo26 import Yolo26


class WideYolo26(Yolo26):
    def __init__(self, classes: int) -> None:
        super().__init__(
            classes=classes, width=0.375, max_channels=1024, repeats=1, shallow_block=Bottleneck,
        )
```

将该结构的训练权重保存为 `model.safetensors`，将下列配置保存为同目录的 `config.json`。标签的顺序应与训练一致。

```json
{
  "format_version": 1,
  "architecture": "yolo26",
  "variant": "n-wide",
  "labels": ["person"],
  "auto_map": {"YoloHFModel": "modeling.WideYolo26"}
}
```

`YoloHFModel` 指向仓库根目录的 Python 模块和家族子类。模块可以相对导入同仓库的 Python 文件。闭集子类接受 `classes` 关键字参数，YOLOE-26 子类采用无参构造并继续使用文本编码器和分词器文件。

```python
from yolo_hf import Detector

detector = Detector.from_pretrained(
    "your-org/wide-yolo26", revision="<模型仓库的提交哈希>", trust_remote_code=True,
)
```

本地模型目录也使用 `trust_remote_code=True`。命令行、gRPC 服务和摄像头示例可传入 `--trust-remote-code` 和 `--revision`。代码执行默认关闭。启用后，模型仓库的 Python 代码在推理进程中执行，建议审查代码并固定到对应的提交。

## 转换官方权重

转换工具通过可选的 `convert` 依赖组调用官方加载器，读取固定来源的 checkpoint。部署时在独立环境安装默认依赖即可运行 safetensors 模型包。

```bash
poetry install --with convert
poetry run python scripts/convert_official.py yolo26 all
```

模型包保留来源和 SHA-256。原版权重采用上游指定的 AGPL-3.0 许可。样图使用官方的 [bus.jpg](https://ultralytics.com/images/bus.jpg) 和 [zidane.jpg](https://ultralytics.com/images/zidane.jpg)。下载后放入 `data-bin/checkpoints/`。

YOLOv8、YOLO11 和 YOLOv10 的官方检测权重使用同一转换入口。YoloV10 还支持 `b` 尺寸。

```bash
poetry run python scripts/convert_official.py yolov8 all
poetry run python scripts/convert_official.py yolo11 all
poetry run python scripts/convert_official.py yolov10 all
```

YOLOE-26 使用文字指定类别。模型包额外包含 `text_encoder.safetensors` 和 `tokenizer.json`，推理时可随请求切换词表。

```bash
poetry run python scripts/convert_official.py yoloe-26 all
poetry run yolo-hf predict ./data-bin/models/yoloe-26n ./data-bin/checkpoints/bus.jpg --prompt person --prompt bus
```

验证转换结果时，在同一设备上比较官方模型和本库的输出。

```bash
poetry run python scripts/validate_official.py yolo26 all data-bin/checkpoints/bus.jpg data-bin/checkpoints/zidane.jpg --device cuda:0
```

## TLS gRPC 服务

```bash
poetry install --extras grpc
scripts/create_dev_certificates.sh localhost
poetry run yolo-hf serve ./data-bin/models/yolo26n \
  --cert data-bin/demo01/tls/server.crt --key data-bin/demo01/tls/server.key
```

协议定义在 [detection.proto](src/yolo_hf/proto/detection.proto)。客户端使用 `ca.crt` 建立 TLS 连接，通过 `Ready` 查询模型、活动流、排队和拒绝量。单图使用 `Detect`。视频使用 `StreamDetect`，先发送选项，再逐帧发送独立 JPEG。每条流按帧号返回结果，坐标对应原始帧。可用 `scripts/run_grpcio_tools.sh` 重新生成 Python stub 和类型声明。

## 摄像头检测

[Demo 01](examples/demo01/README.md) 提供苍渊主题的局域网 HTTPS 摄像头页面，默认使用 YOLO26n。浏览器经 WSS 网关接入同一个 gRPC 双向流服务。

## PyTorch 编译

`--runner eager` 是默认路径。CUDA 上可用 `--runner compile` 启用 Inductor，或用 `--runner reduce-overhead` 让 Inductor 复用 CUDA Graph。编译 profile 由 `--image-size` 决定，启动时会预热。模型定义、权重和调用方式共用，设备布局和编译只在执行层设置。

```bash
poetry run yolo-hf predict ./data-bin/models/yolo26n ./data-bin/checkpoints/bus.jpg \
  --device cuda:0 --runner reduce-overhead --class person

CUDA_VISIBLE_DEVICES=0 scripts/run_benchmarks.sh
```

通过 `Detector.from_pretrained(..., runner="reduce-overhead", device="cuda:0")` 可在 Python 中指定同样的执行策略。gRPC 服务和摄像头示例都接受 `--runner`。性能脚本将原始数据写到 `outputs/bench/`。实测结果见 [A100 推理性能](docs/benchmark.md)。

模型分层参考 [TinyYOLO](https://github.com/pfeatherstone/tinyyolo) 的原生 PyTorch 组织方式。架构和输出以各家族官方权重的对照验证为准。

## Triton 图像前处理

CUDA 路径可选 `--preprocess triton`。它上传 RGB `uint8`，用一个 Triton kernel 完成双线性缩放、补边、归一化和 channels-last 布局转换。默认使用 `--preprocess torch`。Triton 路径要求 NVIDIA CUDA 设备的计算能力至少为 8.0。

```bash
poetry run yolo-hf predict ./data-bin/models/yolo26n ./data-bin/checkpoints/bus.jpg \
  --device cuda:0 --runner reduce-overhead --preprocess triton --class person
```

Python 可用 `Detector.from_pretrained(..., device="cuda:0", preprocess="triton")`。gRPC 服务和摄像头示例也接受 `--preprocess` 或环境变量 `YOLO_PREPROCESS`。

[A100 Triton 实测](docs/triton-benchmark.md)记录前处理、完整检测和冷启动数据。

## 模型前向优化

在通过验证的 A100 PCIe 40 GB、FP16、640 × 640 配置上，可以在权重加载后将 BatchNorm 参数折叠进卷积，再交给 Inductor 编译。默认使用 `off`。

```bash
poetry run yolo-hf predict ./data-bin/models/yolo26n ./data-bin/checkpoints/bus.jpg \
  --device cuda:0 --precision float16 --runner reduce-overhead --preprocess triton \
  --forward-optimization fold-bn --class person
```

Python 使用 `Detector.from_pretrained(..., forward_optimization="fold-bn")`。gRPC 服务和摄像头示例支持同一个命令行选项及环境变量 `YOLO_FORWARD_OPTIMIZATION`。支持的模型和五个架构的对照数据见[模型前向实测](docs/forward-optimization.md)。

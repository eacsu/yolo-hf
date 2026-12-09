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

检测框使用原图的像素坐标 `xyxy`。默认运行在 CPU 和 FP32。使用 `--device cuda:0` 选择 GPU。

## 转换官方权重

转换工具在独立的 Poetry 环境中使用官方加载器读取固定来源的 checkpoint。推理环境只依赖 PyTorch 和 safetensors 运行所需组件。

```bash
poetry install --with convert
poetry run python scripts/convert_official.py yolo26 all
```

模型包保留来源和 SHA-256。原版权重采用上游指定的 AGPL-3.0 许可。示例图片可从 [Ultralytics](https://ultralytics.com/images/bus.jpg) 获取。

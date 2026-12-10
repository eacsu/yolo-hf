"""采集 CUDA Graph kernel 时间和已命名卷积的输入形状。"""

from collections import defaultdict
import json
from pathlib import Path
from typing import Annotated

import torch
from torch.profiler import ProfilerActivity, profile
import typer

from yolo_hf import Detector
from yolo_hf.models.blocks import ConvNormAct
from yolo_hf.weights import ModelConfig, load_model

app = typer.Typer()


def convolution_profiles(model, pixels):
    layers = []

    def record(name):
        def hook(block, inputs, output):
            conv = block.conv
            layers.append({
                "name": name, "shape": list(inputs[0].shape),
                "output_channels": output.shape[1], "kernel": list(conv.kernel_size),
                "stride": list(conv.stride), "groups": conv.groups,
                "silu": isinstance(block.activation, torch.nn.SiLU),
                "channels_last": inputs[0].is_contiguous(memory_format=torch.channels_last),
            })
        return hook

    handles = [layer.register_forward_hook(record(name)) for name, layer in model.named_modules()
               if isinstance(layer, ConvNormAct)]
    try:
        with torch.inference_mode():
            model(pixels)
    finally:
        for handle in handles:
            handle.remove()
    return layers


def kernel_family(name):
    name = name.lower()
    if "_pointwise_silu" in name:
        return "pointwise-silu"
    if "attention" in name or "fmha" in name:
        return "attention"
    if "depthwise" in name or "conv2d_c1_k1_nhwc" in name:
        return "depthwise"
    if "fprop" in name or "convolut" in name or "cudnn" in name:
        return "conv"
    if "gemm" in name or "cublas" in name:
        return "gemm"
    if "copies" in name or "copy" in name or "memcpy" in name:
        return "copy"
    if "triton" in name:
        return "triton"
    return "other"


@app.command()
def diagnose(
    bundle: Annotated[Path, typer.Argument()],
    output: Annotated[Path, typer.Option()],
    device: Annotated[str, typer.Option()] = "cuda:0",
    frames: Annotated[int, typer.Option(min=1)] = 32,
):
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    detector = Detector.from_pretrained(bundle, device=device, dtype=torch.float16, runner="reduce-overhead")
    runtime = detector.runtime
    with torch.inference_mode():
        pixels = runtime.prepare(torch.zeros((1, 3, 640, 640)))
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as trace:
            for _ in range(frames):
                runtime.forward(pixels)
            torch.cuda.synchronize(pixels.device)
        kernels = defaultdict(float)
        families = defaultdict(float)
        for item in trace.events():
            if item.device_type == torch.autograd.DeviceType.CUDA:
                duration = item.time_range.elapsed_us() / frames
                kernels[item.name] += duration
                families[kernel_family(item.name)] += duration
        model = load_model(bundle, ModelConfig.load(bundle)).to(
            device=pixels.device, dtype=pixels.dtype, memory_format=torch.channels_last,
        )
        layers = convolution_profiles(model, pixels)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({
        "model": bundle.name, "frames": frames, "kernel_microseconds_per_frame": dict(families),
        "kernels": dict(sorted(kernels.items(), key=lambda item: -item[1])),
        "layers": layers,
    }, indent=2) + "\n")
    typer.echo(f"{bundle.name}: {dict(families)}")


if __name__ == "__main__":
    app()

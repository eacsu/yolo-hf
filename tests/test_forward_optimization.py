import pytest
import torch
from torch import nn

from yolo_hf.models.blocks import ConvNormAct
from yolo_hf.runtime import ForwardOptimization, PreprocessMode, RuntimeConfig
from yolo_hf.runtime.forward import ForwardPlan, prepare_forward_model
from yolo_hf.runtime.runner import Runner, RunnerMode
from yolo_hf.weights import ModelConfig


def test_fold_conv_norm_preserves_fp32_output_and_source():
    block = ConvNormAct(16, 32).eval()
    with torch.no_grad():
        block.norm.running_mean.uniform_(-0.4, 0.4)
        block.norm.running_var.uniform_(0.5, 1.5)
        block.norm.weight.uniform_(0.5, 1.0)
        block.norm.bias.uniform_(-0.2, 0.2)
    example = torch.randn(1, 16, 8, 8)
    source = nn.Sequential(block)
    optimized = prepare_forward_model(source, ForwardPlan())
    assert isinstance(source[0].norm, nn.BatchNorm2d)
    assert isinstance(optimized[0].norm, nn.Identity)
    assert optimized[0].conv.bias is not None
    torch.testing.assert_close(optimized(example), source(example), atol=2e-6, rtol=1e-5)


def test_runner_uses_original_model_outside_the_optimized_profile(monkeypatch):
    monkeypatch.setattr(torch, "compile", lambda model, **options: model)
    original = nn.Identity()
    optimized = nn.ReLU()
    example = -torch.ones((1, 3, 4, 4))
    runner = Runner(optimized, RunnerMode.COMPILE, example, fallback_model=original)
    assert torch.equal(runner(example), torch.zeros_like(example))
    different_shape = -torch.ones((1, 3, 2, 2))
    assert torch.equal(runner(different_shape), different_shape)
    assert runner.hits == 1 and runner.fallbacks == 1


def test_fold_bn_requires_a_validated_static_profile(monkeypatch):
    labels = tuple(str(class_id) for class_id in range(80))
    config = ModelConfig("yolo26", "n", labels)
    fold_bn = ForwardOptimization.FOLD_BN
    assert RuntimeConfig().forward_plan_for(config, 640, ForwardOptimization.OFF) is None
    with pytest.raises(ValueError, match="requires A100"):
        RuntimeConfig().forward_plan_for(config, 640, fold_bn)

    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _: "NVIDIA A100-PCIE-40GB")
    runtime = RuntimeConfig(
        torch.device("cuda:0"), torch.float16, RunnerMode.REDUCE_OVERHEAD, PreprocessMode.TRITON,
    )
    assert runtime.forward_plan_for(config, 640, fold_bn) == ForwardPlan()
    with pytest.raises(ValueError, match="requires A100"):
        runtime.forward_plan_for(config, 320, fold_bn)
    with pytest.raises(ValueError, match="no validated profile"):
        runtime.forward_plan_for(ModelConfig("yolo26", "s", labels), 640, fold_bn)


def test_triton_pointwise_preserves_convolution_and_silu_semantics():
    if torch.version.cuda is None or not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("requires NVIDIA CUDA compute capability >= 8.0")
    pytest.importorskip("triton")

    device = torch.device("cuda", torch.cuda.current_device())
    layer = nn.Sequential(ConvNormAct(48, 64).eval())
    optimized = prepare_forward_model(layer, ForwardPlan({"0": (32, 32, 32)})).to(device, torch.float16)
    with torch.inference_mode():
        image = torch.randn((1, 48, 23, 24), device=device, dtype=torch.float16)
        image = image.contiguous(memory_format=torch.channels_last)
        expected = optimized[0].fallback(image)
        result = optimized(image)
        torch.testing.assert_close(result, expected, atol=0.003, rtol=0.002)
        assert result.is_contiguous(memory_format=torch.channels_last)
        # 不符合 kernel 布局时，由折叠后的 Torch 卷积计算该层。
        torch.testing.assert_close(optimized(image.contiguous()), optimized[0].fallback(image.contiguous()))

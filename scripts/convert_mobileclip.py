"""还原固定官方 TorchScript 中的 MobileCLIP2-B 参数并核对输出。"""

import gzip
from pathlib import Path
from tempfile import TemporaryDirectory

from safetensors.torch import save_file
from tokenizers import Tokenizer, models
import torch

from yolo_hf.models.yoloe.text import (
    CONTEXT_LENGTH, END_TOKEN, START_TOKEN, VOCAB_SIZE,
    ClipTokenizer, MobileClipTextEncoder, clip_byte_alphabet,
)

# 固定 OpenAI CLIP 版本的 token 输出，涵盖中英文、标点和数字。
REFERENCE_TOKENS = {
    "person": [2533],
    "bus": [2840],
    "traffic light": [3399, 1395],
    "A double-decker bus!": [320, 3200, 268, 21449, 2840, 256],
    "行人": [164, 94, 234, 21078, 374],
    "cafÉ &amp; dog's 123": [15304, 261, 1929, 568, 272, 273, 274],
}


def convert_tokenizer(vocab_path: Path, target: Path) -> None:
    with gzip.open(vocab_path, "rt", encoding="utf-8") as vocab_file:
        rows = vocab_file.read().splitlines()
    # CLIP 使用原始 BPE 文件的前 48,894 条规则。
    merges = [tuple(row.split()) for row in rows[1:48_895]]
    alphabet = list(clip_byte_alphabet().values())
    vocabulary = alphabet + [letter + "</w>" for letter in alphabet]
    vocabulary.extend(left + right for left, right in merges)
    vocabulary.extend(("<|startoftext|>", "<|endoftext|>"))
    if len(vocabulary) != VOCAB_SIZE:
        raise ValueError("Unexpected CLIP BPE vocabulary size")
    bpe = models.BPE({word: index for index, word in enumerate(vocabulary)}, merges, end_of_word_suffix="</w>")
    Tokenizer(bpe).save(str(target))


def recover_frozen_weights(reference, model: MobileClipTextEncoder) -> None:
    # 官方制品已 freeze，权重作为常量保存在图中。索引只适用于清单中固定的 SHA-256。
    constants = reference.code_with_constants[1].const_mapping
    if len(constants) != 151 or constants["c4"].item() != 8:
        raise ValueError("Unexpected official MobileCLIP2-B graph layout")

    state = {
        "token_embedding.weight": constants["c0"],
        "position_embedding": constants["c1"],
        "output_norm.weight": constants["c148"],
        "output_norm.bias": constants["c149"],
        "projection.weight": constants["c150"].T,
    }
    for index in range(len(model.layers)):
        first = 2 if index == 0 else 16 + (index - 1) * 12
        attention_norm, attention_norm_bias = first, first + 1
        attention = 5 if index == 0 else first + 2
        output = attention + (3 if index == 0 else 2)
        mlp_norm = output + 2

        prefix = f"layers.{index}"
        tensors = {
            "attention_norm.weight": constants[f"c{attention_norm}"],
            "attention_norm.bias": constants[f"c{attention_norm_bias}"],
            "attention.in_proj_weight": constants[f"c{attention}"].T,
            "attention.in_proj_bias": constants[f"c{attention + 1}"],
            "attention.out_proj.weight": constants[f"c{output}"].T,
            "attention.out_proj.bias": constants[f"c{output + 1}"],
            "mlp_norm.weight": constants[f"c{mlp_norm}"],
            "mlp_norm.bias": constants[f"c{mlp_norm + 1}"],
            "mlp.0.weight": constants[f"c{mlp_norm + 2}"].T,
            "mlp.0.bias": constants[f"c{mlp_norm + 3}"],
            "mlp.2.weight": constants[f"c{mlp_norm + 4}"].T,
            "mlp.2.bias": constants[f"c{mlp_norm + 5}"],
        }
        state.update({f"{prefix}.{name}": tensor for name, tensor in tensors.items()})
    model.load_state_dict(state, strict=True)


@torch.inference_mode()
def convert_mobileclip(checkpoint: Path, vocab: Path, destination: Path) -> None:
    if destination.exists():
        return
    reference = torch.jit.load(str(checkpoint), map_location="cpu").eval()
    model = MobileClipTextEncoder().eval()
    recover_frozen_weights(reference, model)
    with TemporaryDirectory(dir=destination.parent) as working:
        folder = Path(working) / destination.name
        folder.mkdir()
        convert_tokenizer(vocab, folder / "tokenizer.json")
        tokens = ClipTokenizer(folder)(tuple(REFERENCE_TOKENS))
        for row, expected in zip(tokens.tolist(), REFERENCE_TOKENS.values(), strict=True):
            sequence = [START_TOKEN, *expected, END_TOKEN]
            assert row == sequence + [0] * (CONTEXT_LENGTH - len(sequence))
        torch.testing.assert_close(model(tokens), reference(tokens), rtol=1e-4, atol=2e-5)
        weights = folder / "text_encoder.safetensors"
        save_file(model.state_dict(), weights, metadata={"format": "pt"})
        weights.chmod(0o644)
        folder.rename(destination)

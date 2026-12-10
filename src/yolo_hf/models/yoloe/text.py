"""MobileCLIP2-B 文本塔和兼容 CLIP 的 BPE 输入。"""

from collections.abc import Sequence
import html
from pathlib import Path

import ftfy
import regex
from tokenizers import Tokenizer
import torch
from torch import Tensor, nn
from torch.nn import functional as F

CONTEXT_LENGTH = 77
VOCAB_SIZE = 49_408
EMBEDDING_WIDTH = 512
TRANSFORMER_LAYERS = 12
ATTENTION_HEADS = 8
START_TOKEN = VOCAB_SIZE - 2
END_TOKEN = VOCAB_SIZE - 1

_TOKEN_PATTERN = regex.compile(
    r"<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|\p{N}|[^\s\p{L}\p{N}]+",
)


def clip_byte_alphabet() -> dict[int, str]:
    """映射字节到可显示字符，以免 BPE 字母表中的空白被分词器吞掉。"""
    printable = (*range(33, 127), *range(161, 173), *range(174, 256))
    alphabet = {value: chr(value) for value in printable}
    extra_symbols = (value for value in range(256) if value not in printable)
    alphabet.update((value, chr(256 + index)) for index, value in enumerate(extra_symbols))
    return alphabet


class ClipTokenizer:
    """将文本提示转换为与 MobileCLIP2-B 词表兼容的整数序列。"""

    def __init__(self, directory: Path) -> None:
        """从模型目录读取 BPE 词表，并准备 CLIP 字节编码映射。"""
        self.bpe = Tokenizer.from_file(str(directory / "tokenizer.json")).model
        self.byte_alphabet = clip_byte_alphabet()

    def __call__(self, prompts: Sequence[str]) -> Tensor:
        """按提示词顺序返回 `[P, 77]` 的 token ID，使用零值补齐。"""
        encoded = []
        for prompt in prompts:
            cleaned = html.unescape(html.unescape(ftfy.fix_text(prompt))).lower()
            token_ids = [START_TOKEN]
            for token in _TOKEN_PATTERN.findall(cleaned):
                if token in {"<|startoftext|>", "<|endoftext|>"}:
                    token_ids.append(START_TOKEN if token == "<|startoftext|>" else END_TOKEN)
                else:
                    byte_symbols = "".join(self.byte_alphabet[value] for value in token.encode("utf-8"))
                    token_ids.extend(piece.id for piece in self.bpe.tokenize(byte_symbols))
            # 截断时预留结束符的位置，文本塔会使用这个位置做池化。
            token_ids = [*token_ids[:CONTEXT_LENGTH - 1], END_TOKEN]
            encoded.append(token_ids + [0] * (CONTEXT_LENGTH - len(token_ids)))
        return torch.tensor(encoded, dtype=torch.long)


class TextTransformerBlock(nn.Module):
    """采用预归一化和残差连接的文本 Transformer 层。"""

    def __init__(self) -> None:
        """创建自注意力与通道扩展四倍的前馈网络。"""
        super().__init__()
        width = EMBEDDING_WIDTH
        self.attention_norm = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, ATTENTION_HEADS, batch_first=True)
        self.mlp_norm = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, features: Tensor, causal_mask: Tensor) -> Tensor:
        """按因果掩码限制可见位置，返回与输入形状相同的文本特征。"""
        normalized = self.attention_norm(features)
        attended, _ = self.attention(
            normalized, normalized, normalized, attn_mask=causal_mask, need_weights=False,
        )
        features = features + attended
        return features + self.mlp(self.mlp_norm(features))


class MobileClipTextEncoder(nn.Module):
    """将固定长度的 token 序列编码为归一化的句向量。"""

    def __init__(self) -> None:
        """构造可从 MobileCLIP2-B 权重加载的文本塔。"""
        super().__init__()
        self.token_embedding = nn.Embedding(VOCAB_SIZE, EMBEDDING_WIDTH)
        self.position_embedding = nn.Parameter(torch.empty(CONTEXT_LENGTH, EMBEDDING_WIDTH))
        self.layers = nn.ModuleList(TextTransformerBlock() for _ in range(TRANSFORMER_LAYERS))
        self.output_norm = nn.LayerNorm(EMBEDDING_WIDTH)
        self.projection = nn.Linear(EMBEDDING_WIDTH, EMBEDDING_WIDTH, bias=False)
        mask = torch.ones(CONTEXT_LENGTH, CONTEXT_LENGTH, dtype=torch.bool).triu(1)
        # 因果掩码由序列长度确定，加载 safetensors 时无需提供这个缓冲区。
        self.register_buffer("causal_mask", mask, persistent=False)

    def forward(self, tokens: Tensor) -> Tensor:
        """接收 `[P, 77]` 的 token ID，在结束符处池化并返回 `[P, 512]` 向量。"""
        features = self.token_embedding(tokens) + self.position_embedding
        for layer in self.layers:
            features = layer(features, self.causal_mask)
        features = self.output_norm(features)
        end = tokens.argmax(dim=1)  # CLIP 的结束符拥有词表中最大的 ID。
        pooled = features[torch.arange(tokens.shape[0], device=tokens.device), end]
        return F.normalize(self.projection(pooled), dim=-1)

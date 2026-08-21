"""Week 7 · 组装 Transformer：你的第一个 GPT（参考答案）。

依赖你在 Week 5-6 写好的部件（同包内的 modules.py / attention.py）。
"""

import torch
from torch import nn

from .attention import RotaryPositionalEmbedding, scaled_dot_product_attention
from .modules import Embedding, Linear, RMSNorm, SwiGLU


class MultiHeadSelfAttention(nn.Module):
    """多头自注意力（带因果掩码，可选 RoPE）。

    把 d_model 切成 num_heads 份，每份独立做缩放点积注意力，最后拼接 + 输出投影。
    张量形状之旅：(B, T, d_model) → (B, H, T, d_k) → 注意力 → (B, T, d_model)。
    """

    def __init__(self, d_model: int, num_heads: int, rope: RotaryPositionalEmbedding | None = None):
        super().__init__()
        assert d_model % num_heads == 0, "d_model 必须能被 num_heads 整除"
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.rope = rope
        self.q_proj = Linear(d_model, d_model)
        self.k_proj = Linear(d_model, d_model)
        self.v_proj = Linear(d_model, d_model)
        self.o_proj = Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        # (B, T, d_model) → (B, H, T, d_k)：让每个头独立成"批次"
        q = self.q_proj(x).view(B, T, self.num_heads, self.d_k).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.num_heads, self.d_k).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.num_heads, self.d_k).transpose(1, 2)
        if self.rope is not None:
            positions = torch.arange(T, device=x.device)
            q = self.rope(q, positions)
            k = self.rope(k, positions)
        # 因果掩码：第 i 个位置只能看 0..i
        mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device))
        out = scaled_dot_product_attention(q, k, v, mask=mask)
        # (B, H, T, d_k) → (B, T, d_model)
        out = out.transpose(1, 2).reshape(B, T, self.d_model)
        return self.o_proj(out)


class TransformerBlock(nn.Module):
    """一个 Transformer 块（pre-norm 结构）：

        x = x + Attention(RMSNorm(x))
        x = x + SwiGLU(RMSNorm(x))

    残差连接让梯度有"高速公路"，pre-norm 让训练更稳定（教程里讲为什么）。
    """

    def __init__(self, d_model: int, num_heads: int, d_ff: int,
                 rope: RotaryPositionalEmbedding | None = None):
        super().__init__()
        self.ln1 = RMSNorm(d_model)
        self.attn = MultiHeadSelfAttention(d_model, num_heads, rope)
        self.ln2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class TransformerLM(nn.Module):
    """完整的 Transformer 语言模型：

        token ids → Embedding → N × TransformerBlock → RMSNorm → Linear(lm head) → logits
    """

    def __init__(self, vocab_size: int, d_model: int, num_layers: int, num_heads: int,
                 d_ff: int, rope_theta: float = 10000.0, max_seq_len: int = 256):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.token_embedding = Embedding(vocab_size, d_model)
        # 所有块共享同一份 RoPE 角度表（cos/sin 是固定的，不是参数）
        rope = RotaryPositionalEmbedding(rope_theta, d_model // num_heads, max_seq_len)
        self.blocks = nn.ModuleList(
            TransformerBlock(d_model, num_heads, d_ff, rope) for _ in range(num_layers)
        )
        self.ln_final = RMSNorm(d_model)
        self.lm_head = Linear(d_model, vocab_size)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        x = self.token_embedding(token_ids)
        for block in self.blocks:
            x = block(x)
        return self.lm_head(self.ln_final(x))


def num_parameters(model: nn.Module) -> int:
    """数出模型一共有多少个可训练参数。"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

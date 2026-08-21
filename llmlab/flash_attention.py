"""Week 12 · FlashAttention：分块 + 在线 softmax（战场版）。

对应 learning-guide/week12。先写 PyTorch 分块版理解算法，再写 Triton 版。
"""

import math

import torch
import triton
import triton.language as tl


def flash_attention_torch(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor,
                          block_size: int = 32, causal: bool = True) -> torch.Tensor:
    """分块在线 softmax 注意力（PyTorch 版）。

    提示（教程 Week 12 第 3 章逐行带写）：
      维护三个"运行状态"：m（每行见到的最大分）、l（分母累计）、O（未归一化输出）；
      每扫一块 K：
        S = Q @ Kbᵀ / √d（因果时把未来列置 -inf）
        m_new = max(m, S 的行最大值)
        P = exp(S - m_new)；alpha = exp(m - m_new)
        l ← l·alpha + P 的行和；O ← O·alpha + P @ Vb；m ← m_new
      最后返回 O / l。
    """
    raise NotImplementedError("TODO: Week 12 —— PyTorch 分块注意力")


@triton.jit
def _flash_fwd_kernel(Q, K, V, O,
                      stride_qb, stride_qm, stride_qk,
                      stride_kb, stride_kn, stride_kk,
                      stride_vb, stride_vn, stride_vk,
                      stride_ob, stride_om, stride_ok,
                      N_CTX, SCALE,
                      D: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                      CAUSAL: tl.constexpr):
    """FlashAttention forward：一个 program 处理"一个 batch·head 的一个 query 块"。

    提示：结构 = Week 11 kernel 的指针套路 + 上面 PyTorch 版的在线 softmax 循环；
    tl.dot(q, tl.trans(k)) 算块内分数；CAUSAL 时 k 块只扫到 (pid_m+1)*BLOCK_M，
    并用 tl.where(offs_m[:,None] >= offs_n[None,:], s, -inf) 遮掉对角块的未来。
    """
    raise NotImplementedError("TODO: Week 12 —— FlashAttention kernel")


def flash_attention_triton(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor,
                           causal: bool = True, block_m: int = 32, block_n: int = 32) -> torch.Tensor:
    """FlashAttention forward（Triton 版启动器）。

    提示：(B,H,T,D) reshape 成 (B*H,T,D)；grid = (cdiv(T, block_m), B*H)；
    scale = 1/√D；按 stride 传指针。
    """
    raise NotImplementedError("TODO: Week 12 —— FlashAttention 启动器")

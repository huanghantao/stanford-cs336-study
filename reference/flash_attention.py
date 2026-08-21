"""Week 12 · FlashAttention：分块 + 在线 softmax（参考答案）。

对应 learning-guide/week12。两个版本：
  - flash_attention_torch：纯 PyTorch 分块版（看得懂算法）；
  - flash_attention_triton：Triton kernel 版（真省显存，forward）。
两者结果与朴素注意力完全一致（数值误差内）。
"""

import math

import torch
import triton
import triton.language as tl


def flash_attention_torch(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor,
                          block_size: int = 32, causal: bool = True) -> torch.Tensor:
    """分块在线 softmax 注意力（PyTorch 版，帮助理解算法）。

    不构造完整的 (M, N) 分数矩阵，而是扫一块 K 就更新一次"运行最大值 m、
    运行分母 l、未归一化输出 O"，扫完所有块后 O/l 就是答案。

    Q: (..., M, d)，K: (..., N, d)，V: (..., N, d_v) → 输出 (..., M, d_v)。
    """
    d = Q.shape[-1]
    M, N = Q.shape[-2], K.shape[-2]
    scale = 1.0 / math.sqrt(d)
    m = torch.full(Q.shape[:-1], float("-inf"), device=Q.device, dtype=Q.dtype)  # (..., M)
    l = torch.zeros(Q.shape[:-1], device=Q.device, dtype=Q.dtype)
    O = torch.zeros(*Q.shape[:-1], V.shape[-1], device=Q.device, dtype=Q.dtype)
    q_pos = torch.arange(M, device=Q.device)
    for start in range(0, N, block_size):
        Kb = K[..., start:start + block_size, :]
        Vb = V[..., start:start + block_size, :]
        S = Q @ Kb.transpose(-2, -1) * scale  # (..., M, bs)
        if causal:
            k_pos = start + torch.arange(Kb.shape[-2], device=Q.device)
            S = S.masked_fill(q_pos[:, None] < k_pos[None, :], float("-inf"))
        m_new = torch.maximum(m, S.max(dim=-1).values)
        P = (S - m_new.unsqueeze(-1)).exp()
        alpha = (m - m_new).exp()
        l = l * alpha + P.sum(dim=-1)
        O = O * alpha.unsqueeze(-1) + P @ Vb
        m = m_new
    return O / l.unsqueeze(-1)


@triton.jit
def _flash_fwd_kernel(Q, K, V, O,
                      stride_qb, stride_qm, stride_qk,
                      stride_kb, stride_kn, stride_kk,
                      stride_vb, stride_vn, stride_vk,
                      stride_ob, stride_om, stride_ok,
                      N_CTX, SCALE,
                      D: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                      CAUSAL: tl.constexpr):
    """FlashAttention forward：一个 program 处理"一个 batch·head 的一个 query 块"。"""
    pid_m = tl.program_id(0)   # 第几个 query 块
    pid_b = tl.program_id(1)   # 第几个 (batch × head)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D)
    q = tl.load(Q + pid_b * stride_qb + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qk,
                mask=offs_m[:, None] < N_CTX, other=0.0)
    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)  # 运行最大值
    l_i = tl.zeros([BLOCK_M], tl.float32)                # 运行分母
    acc = tl.zeros([BLOCK_M, D], tl.float32)             # 未归一化输出
    if CAUSAL:
        hi = (pid_m + 1) * BLOCK_M   # 因果：只需扫到自己这块的对角线
    else:
        hi = N_CTX
    for start_n in range(0, hi, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        k = tl.load(K + pid_b * stride_kb + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kk,
                    mask=offs_n[:, None] < N_CTX, other=0.0)
        s = tl.dot(q, tl.trans(k), input_precision="ieee") * SCALE
        # 越界列与"未来"列都置 -inf
        s = tl.where(offs_n[None, :] < N_CTX, s, float("-inf"))
        if CAUSAL:
            s = tl.where(offs_m[:, None] >= offs_n[None, :], s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.exp(s - m_new[:, None])
        alpha = tl.exp(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(V + pid_b * stride_vb + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vk,
                    mask=offs_n[:, None] < N_CTX, other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v, input_precision="ieee")
        m_i = m_new
    acc = acc / l_i[:, None]
    tl.store(O + pid_b * stride_ob + offs_m[:, None] * stride_om + offs_d[None, :] * stride_ok,
             acc.to(O.dtype.element_ty), mask=offs_m[:, None] < N_CTX)


def flash_attention_triton(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor,
                           causal: bool = True, block_m: int = 32, block_n: int = 32) -> torch.Tensor:
    """FlashAttention forward（Triton 版）。

    Q/K/V: (B, H, T, D) 的 CUDA 张量；D 需为 2 的幂且 ≥16（tl.dot 的要求）。
    """
    assert Q.is_cuda, "Triton kernel 需要 CUDA 张量"
    B, H, M, D = Q.shape
    assert D in (16, 32, 64, 128), "教程版要求 head dim 是 2 的幂（16/32/64/128）"
    q = Q.reshape(B * H, M, D).contiguous()
    k = K.reshape(B * H, M, D).contiguous()
    v = V.reshape(B * H, M, V.shape[-1]).contiguous()
    o = torch.empty_like(q)
    scale = 1.0 / math.sqrt(D)
    grid = (triton.cdiv(M, block_m), B * H)
    _flash_fwd_kernel[grid](
        q, k, v, o,
        q.stride(0), q.stride(1), q.stride(2),
        k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2),
        o.stride(0), o.stride(1), o.stride(2),
        M, scale,
        D=D, BLOCK_M=block_m, BLOCK_N=block_n, CAUSAL=causal,
    )
    return o.view(B, H, M, D)

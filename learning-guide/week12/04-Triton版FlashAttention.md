# 第 4 章：Triton 版 FlashAttention

> 本章你将：
> - 完成本课程的"毕业设计"：把同一个算法搬进 Triton kernel——一个 program 管一个 query 块，K 块循环**只扫到对角线**，真正吃到因果红利；
> - 逐行读懂 `_flash_fwd_kernel`：Week 11 的指针套路 + 上一章的在线 softmax，`tl.dot` 登场；
> - 搞懂启动器 `flash_attention_triton`：为什么 reshape 成 `(B·H, T, D)`、stride 是什么、grid 为什么是二维；
> - 亲历（或避开）本课程真实踩过的坑：`input_precision="ieee"`——TF32 默认精度让对拍测试怎么都过不了；
> - 跑绿 `bash scripts/gpu_pytest.sh w12` 全部 5 个测试，为系统篇最难的一周收官。

---

## 4.1 从 PyTorch 版到 kernel：分工方式变了

上一章的 PyTorch 版，算法已经完美，但有两个"慢"：

1. **Python 循环**：每块一次 `@`，GPU 启动一次 kernel 只做一小块，大部分时间在等 Python 发号施令；
2. **全扫**：因果下右上角的块白算（状态不动但计算照做）。

Triton 版把两件事一起解决，核心是**换一个分工方式**：

- PyTorch 版：一个循环，**所有 Q 行一起**，一块一块扫 K；
- Triton 版：grid 里的**每个 program 独立负责一个 Q 块**（比如 32 行），program 内部自己循环扫 K 块——扫多远自己说了算。

于是因果红利终于落袋：第 `pid_m` 个 Q 块只含位置 `pid_m * BLOCK_M` 到 `(pid_m + 1) * BLOCK_M - 1` 的 query，它们最远只需看到 key `(pid_m + 1) * BLOCK_M - 1`——所以 K 循环的上界就是 `(pid_m + 1) * BLOCK_M`，**右上角的块根本不进循环**。回头再看一眼图 `w12d1_flash_tiling.png`：每个 program 恰好扫完自己那一行里带编号的块，斜线块一个都不碰。64 块的行只扫 1 块、第 8 行扫 8 块——平均省一半。

> 💡 **你可能会问：为什么不一个 program 管一行，而是管一块（32 行）？**
>
> 因为 `tl.dot`（调用 tensor core 的块级矩阵乘）要求输入是二维块、且每维至少 16——"一行对一块"的向量运算吃不到 tensor core。块对块才是 GPU 的主场，这和 Week 11 softmax kernel"一个 program 管一行"不一样：那次是逐元素归约，这次是矩阵乘。

---

## 4.2 启动器逐行讲：reshape、stride、grid

kernel 在 GPU 上跑，启动器在 CPU 上负责"备料、分工、发射"（Week 11 的两段式）。参考答案（`reference/flash_attention.py`）全文：

```python
def flash_attention_triton(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor,
                           causal: bool = True, block_m: int = 32, block_n: int = 32) -> torch.Tensor:
    """FlashAttention forward（Triton 版）。"""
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
```

逐段讲：

1. **`assert Q.is_cuda`**：Triton kernel 只在 GPU 上跑。输入必须是 CUDA 张量，否则后面的一切免谈（这也是为什么本周测试必须 sync 到 GPU 服务器）。
2. **`B, H, M, D = Q.shape`**：这次的输入是**四维** `(batch, heads, seq, head_dim)`——和 Week 7 多头注意力内部的形状一致。教程版要求 Q/K/V 等长（`M = N`），所以启动器只传一个 `M` 当 `N_CTX`。
3. **`assert D in (16, 32, 64, 128)`**：`tl.dot` 要求每维 $\geq 16$，而 `tl.arange(0, D)` 要求 `D` 是 2 的幂。真实 head dim（64、128）都满足。
4. **`reshape(B * H, M, D).contiguous()`**——两个动作：
   - `reshape`：把 batch 和 head 两维**压成一维**。kernel 不用知道"batch 和 head 是两个维度"——对它来说每个 `(batch, head)` 组合就是一份独立的 Q/K/V，压平后一个 program id 就能索引；
   - `.contiguous()`：保证张量在内存里**连续存放**。`reshape` 出来的通常是连续的，但万一调用者传进来的是 transpose 过的"视图"（内存乱序），指针算术就会读错位置。`contiguous()` 是"不是连续就复制一份连续的，是就原样返回"——便宜的保险。
5. **`o = torch.empty_like(q)`**：输出和 q 同形状同 dtype，`empty` 不初始化（kernel 会写满它）。
6. **`grid = (triton.cdiv(M, block_m), B * H)`**——**二维 grid**，本章分工的直接体现：
   - 第 0 轴：Q 块个数。`triton.cdiv` = 向上取整除法（ceiling division），$M = 64$、块 32 → 2 个 Q 块；$M = 96$、块 32 → 3 个；
   - 第 1 轴：$B \times H$ 份独立的 Q/K/V。
   - 总 program 数 = 两轴相乘，每个 program 对应"**某份数据的一个 Q 块**"。
7. **`_flash_fwd_kernel[grid](...)`**：发射。参数分三类：
   - **张量指针**：`q, k, v, o`——传进 kernel 后变成"指向显存的指针"；
   - **stride**：每个张量 3 个数（下一节细讲）；
   - **标量与编译期常量**：`M`（运行期值，kernel 里叫 `N_CTX`）、`scale`，以及带 `tl.constexpr` 标注的 `D / BLOCK_M / BLOCK_N / CAUSAL`——`constexpr` 表示"编译期就定死"，不同取值会编译出不同版本的 kernel（Week 11 的 `BLOCK_SIZE` 同款机制）。`CAUSAL` 是 constexpr 的好处：`if CAUSAL:` 在编译期就剪掉，非因果版 kernel 里连 mask 代码都不存在。
8. **`return o.view(B, H, M, D)`**：把 `(B·H, M, D)` 还原成四维交还调用者。

> ⚠️ **易踩坑：`reshape` vs `view`。** 入口用 `reshape`（不连续时会复制，保证成功），出口用 `view`（要求连续——但 `o` 是我们刚 `empty_like` 出来的，必然连续）。搞反了：入口用 `view` 遇到非连续输入会直接报错。

---

## 4.3 stride：指针世界的"步长表"

启动器传了 12 个 stride，它们是什么？

回忆 Week 11：kernel 收到的是**指针**（显存里某个起始地址），读数据靠"指针 + 偏移"。一个 `(B·H, M, D)` 的三维连续张量在显存里就是一长排数，元素 `(b, i, j)` 的位置是：

$$
\text{地址} = \text{基址} + b \times \text{stride}_0 + i \times \text{stride}_1 + j \times \text{stride}_2
$$

**stride（步长）就是"沿某一维走一步，要跳过多少个元素"**。连续张量 `(B·H, M, D)` 的 stride 是 $(M \times D,\ D,\ 1)$：换一个 head 要跳整块 $M \times D$，换一行跳 $D$ 个，换一列走 1 个。

为什么不写死、要让启动器传进来？因为 kernel 不该假设内存布局——把 stride 当参数传，同一份 kernel 代码就能服务任何布局的张量。这是 CUDA/Triton 世界的通行规矩。

看 kernel 里的实际使用（读 Q 块那一行）：

```python
q = tl.load(Q + pid_b * stride_qb + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qk,
            mask=offs_m[:, None] < N_CTX, other=0.0)
```

对着公式读：`Q` 是基址；`pid_b * stride_qb` 跳到第 `pid_b` 份（某个 batch·head）；`offs_m[:, None] * stride_qm` 是本 Q 块的行号（列向量 $(32, 1)$）乘行步长；`offs_d[None, :] * stride_qk` 是列号（行向量 $(1, D)$）乘列步长。三者相加、广播，得到 $(32, D)$ 的地址矩阵，`tl.load` 一次把整块读进 SRAM。

---

## 4.4 kernel 逐段讲（上）：领任务、初始化

```python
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
```

对照 Week 11 的老套路，新东西只有几处：

1. **两个 `program_id`**：二维 grid 自然有两个编号。`pid_m`（第 0 轴）= 我管第几个 Q 块；`pid_b`（第 1 轴）= 我管第几份数据（batch·head 压平后的编号）。
2. **`offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)`**：本块 32 个 query 的全局行号——和 Week 11 `offsets` 一模一样的配方。
3. **load q 带 mask**：$M$ 不整除 `BLOCK_M` 时最后一块越界，`mask=offs_m < N_CTX` 守住边界，越界位置填 0（`other=0.0`）。填 0 安全吗？这些行的输出最后不会写回（store 也带同样的 mask），算成什么都无所谓。
4. **三个状态**：`m_i` / `l_i` / `acc`——就是 PyTorch 版的 `m` / `l` / `O`，只是现在只覆盖**本块 32 行**。注意全部显式用 `tl.float32`：哪怕输入是 fp16，累积状态也用 fp32 保精度（真实场景的习惯，本次测试输入本来就是 fp32）。
5. **因果的循环上界 `hi`**：本节开头讲的分工红利落在这三行——因果时 `hi = (pid_m + 1) * BLOCK_M`，K 循环扫到对角线所在块就停；非因果扫全程 `N_CTX`。因为 `CAUSAL` 是 `tl.constexpr`，这个 if 在编译期就选定分支。

---

## 4.5 kernel 逐段讲（中）：K 块循环——在线 softmax 的 kernel 版

主循环来了。和 PyTorch 版逐行对照，你会发现逻辑**一行不差**，只是全部换成了 Triton 词汇：

```python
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
```

逐行讲：

1. **`offs_n`、load k**：本 K 块的全局列号，指针算术和 q 同款，mask 守边界（$N$ 不整除 `BLOCK_N` 时）。
2. **`s = tl.dot(q, tl.trans(k), ...) * SCALE`**：块级矩阵乘！`tl.dot` 要求两边都是二维块、每维 $\geq 16$——这就是为什么 Q 块要 32 行、`D` 要 $\geq 16$。`tl.trans(k)` 转置成 $(D, 32)$，点出 $(32, 32)$ 的块分数。`input_precision="ieee"` 是 4.6 节的主角，先记住它在这。
3. **两道 mask**——kernel 里没有 `masked_fill`，用 `tl.where`（三元选择：条件真取前者、假取后者）：
   - `tl.where(offs_n[None, :] < N_CTX, s, -inf)`：**越界列**置 $-\infty$。load 时越界位置填的是 0，算出的分数是垃圾值 0——不能让它混进 softmax，必须遮掉；
   - `tl.where(offs_m[:, None] >= offs_n[None, :], s, -inf)`：**因果 mask**。`offs_m >= offs_n` 即"query 位置不早于 key 位置"才保留——就是 PyTorch 版 `q_pos < k_pos` 置 $-\infty$ 的反面写法。注意它在**对角块**内逐元素生效：对角块里一半是未来，靠这一行精确遮掉。
4. **四行更新**——和 PyTorch 版一一对应：

   | PyTorch 版 | Triton 版 |
   |---|---|
   | `torch.maximum(m, S.max(dim=-1).values)` | `tl.maximum(m_i, tl.max(s, 1))` |
   | `(S - m_new.unsqueeze(-1)).exp()` | `tl.exp(s - m_new[:, None])` |
   | `l * alpha + P.sum(dim=-1)` | `l_i * alpha + tl.sum(p, 1)` |
   | `O * alpha.unsqueeze(-1) + P @ Vb` | `acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)` |

   Triton 里 `unsqueeze(-1)` 写成 `[:, None]`（numpy 风格索引）；`tl.max(s, 1)` / `tl.sum(p, 1)` 的 `1` 是沿第 1 轴归约（Week 11 softmax kernel 用过）。
5. **`p.to(v.dtype)`**：`p` 是 fp32（由 fp32 的 `s` 算来），`tl.dot` 要求两边 dtype 一致，转成和 `v` 相同再乘。忘了这步，dtype 不匹配直接编译报错。
6. **`m_i = m_new`**：和 PyTorch 版一样的顺序纪律——`p`、`alpha`、`l_i`、`acc` 全用完旧基准后才能覆盖。

---

## 4.6 kernel 逐段讲（下）：收尾写回 + ⚠️ TF32 的坑

```python
    acc = acc / l_i[:, None]
    tl.store(O + pid_b * stride_ob + offs_m[:, None] * stride_om + offs_d[None, :] * stride_ok,
             acc.to(O.dtype.element_ty), mask=offs_m[:, None] < N_CTX)
```

收尾两件事：`acc / l_i` 归一化（补维广播，老规矩）；`tl.store` 写回——指针算术和 load 对称，`acc.to(O.dtype.element_ty)` 把 fp32 的累积转成输出要求的 dtype，mask 把越界行挡在门外（越界行算了垃圾，但绝不写回）。

至此 kernel 讲完。现在请出本章最大的坑——它是本课程开发时**真实踩过的**，值得你专门敬畏：

> ⚠️ **易踩坑：`input_precision="ieee"`——TF32 的暗箭。**
>
> 现象：kernel 逻辑检查了十遍，一字不差，但对拍测试就是挂——`allclose(atol=1e-4)` 总差着 $10^{-3}$ 量级，因果非因果都挂。
>
> 真凶：`tl.dot` 在 Ampere 及以后的 GPU 上，对 fp32 输入**默认用 TF32 精度**（TensorFloat-32：指数 8 位和 fp32 一样，但尾数只有 10 位——fp32 是 23 位）。TF32 快得多，代价是每次矩阵乘引入 $10^{-3}$ 量级的舍入误差。两次 `tl.dot`（$QK^T$ 和 $PV$）下来，误差轻松超过对拍容忍度 $10^{-4}$。
>
> 解法：显式声明 `input_precision="ieee"`——"用真 fp32 算，别偷偷降级"。加上它，对拍立刻绿。
>
> 教训带走：**在 GPU 上，"fp32 输入"不等于"fp32 计算"**——矩阵乘、卷积都可能被静默降级到 TF32（PyTorch 的 `torch.backends.cuda.matmul` 也有同款开关）。和 Week 10 混合精度那章呼应：精度是性能旋钮，但你得知道旋钮在哪、默认在什么位置。

---

## 4.7 测试讲读与本周收官

最后两个测试（`tests/test_w12_flash.py`）：

```python
def test_flash_triton_matches_naive(mod):
    if not torch.cuda.is_available():
        pytest.skip("需要 CUDA GPU")
    ...
    Q = torch.randn(1, 2, 64, 32, device="cuda")   # (B, H, T, D) = (1, 2, 64, 32)
    out = fa.flash_attention_triton(Q, K, V, causal=True)
    assert torch.allclose(out, ref, atol=1e-4)
```

注意三件事：**四维输入**（batch、head 都上场，考 reshape 和 `pid_b`）；**开头就检查 CUDA**（没 GPU 直接跳过，这也是本周必须在 GPU 服务器跑测试的原因）；**容忍度放宽到 $10^{-4}$**（kernel 的浮点顺序和 PyTorch 不同，误差略大——但前提是 `ieee` 精度，TF32 下 $10^{-3}$ 的误差照样挂）。第二个测试 `test_flash_triton_non_causal` 用 $(2, 1, 96, 16)$、非因果，再考一遍 batch 维和 `CAUSAL=False` 的编译分支。

sync 到 GPU 服务器，跑：

```bash
bash scripts/gpu_pytest.sh w12
```

5 个测试全绿，Week 12——全课程最难的一周——拿下。

> 📌 **AI 联系：** 你刚写的 `_flash_fwd_kernel` 就是 FlashAttention forward 的完整骨架：tiling、在线 softmax、因果跳过、tensor core 矩阵乘，一个不少。工业版（FlashAttention-2/3、PyTorch SDPA 的 flash 后端、vLLM）在此之上做的是工程打磨：更大的块调优、fp16/bf16、变长序列（varlen）、非方阵、多 GPU。**思想你已全部拥有。** 下次看到 LLM 推理框架里"attention backend: flash"的日志，你知道里面在发生什么。

> 💡 **你可能会问：backward 呢？训练要反向传播啊。**
>
> 问得好——FlashAttention 的反向是另一个精妙设计：前向**只存** $m$、$l$ 和输出（$O(N)$），反向时把分数块**重新算一遍**来重建梯度所需的 $P$（用省显存换一点重算）。这就是"挑战题"：去读 FlashAttention 论文的 Algorithm 2，或者 Triton 官方教程 `fused-attention` 的 backward 部分——你会发现每个零件你都认识。

> 📌 **划重点：** Triton 版 = 一个 program 管一个 Q 块（二维 grid：Q 块 × batch·head）+ K 循环（因果时 `hi = (pid_m+1) * BLOCK_M`，只扫到对角线）+ 在线 softmax 四行更新 + `tl.dot` 走 tensor core。启动器负责 reshape `(B·H, T, D)`、`contiguous`、传 stride。最大的坑：`tl.dot` 默认 TF32 精度，必须 `input_precision="ieee"` 才能过 $10^{-4}$ 对拍。

---

## 动手练习

1. 实现 `llmlab/flash_attention.py` 的 `_flash_fwd_kernel` 和 `flash_attention_triton`（对照 4.4、4.5 节，先自己写），sync 后跑 `bash scripts/gpu_pytest.sh w12`，确认 5 个测试**全部**变绿。
2. 亲眼见证 TF32 的坑：把两处 `input_precision="ieee"` 删掉（恢复默认），sync 重跑 `bash scripts/gpu_pytest.sh w12`，观察两个 triton 测试的误差数字（`Max absolute difference` 是多少？），然后改回来。这个实验 5 分钟，印象深刻一年。
3. 思考题：$B = 8$、$H = 16$、$T = 4096$、`block_m = block_n = 32`、因果。grid 里一共多少个 program？因果比非因果省了多少次 K 块迭代（比例）？

## 参考答案

第 1 题实现见 `reference/flash_attention.py` 的 `_flash_fwd_kernel` 和 `flash_attention_triton`（卡住先看 Week 11 的两个 kernel 热身，再看答案）。

第 2 题：删掉后误差通常在 $10^{-3}$ 量级（比如 0.002~0.01，随随机种子浮动），远超 `atol=1e-4`，两个 triton 测试挂；改回 `"ieee"` 立刻全绿。误差数字本身不重要，重要的是你亲眼看到了"默认精度"这只看不见的手。

第 3 题：grid $= (\lceil 4096/32 \rceil,\ 8 \times 16) = (128, 128)$，共 $128 \times 128 = 16384$ 个 program。每个 program 的 K 迭代数：非因果恒为 $4096/32 = 128$ 次；因果时第 `pid_m` 个 Q 块只扫 `(pid_m + 1) * 32 / 32 = pid_m + 1` 次，平均 $(1 + 128) / 2 = 64.5$ 次——**省了约一半**（精确比例 $64.5 / 128 \approx 50.4\%$），正是图 `w12d1_flash_tiling.png` 里斜线块占的那一半。

---

恭喜你啃完了全课程最难的一周：从 $N^2$ 显存账，到在线 softmax 的推导，到两个亲手写的实现，再到 TF32 的坑——你已经站在系统优化的门槛上了。下周换个战场：一张卡不够用了，把训练摊到多张卡上。

👉 **[Week 13：分布式训练——多张卡一起干活](../week13/README.md)**

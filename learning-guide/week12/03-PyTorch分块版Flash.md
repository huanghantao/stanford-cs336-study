# 第 3 章：PyTorch 分块版 Flash

> 本章你将：
> - 看懂 FlashAttention 的"扫描地图"：按 Q 块逐行、行内从左到右扫 K 块，因果时上三角块直接跳过；
> - 把上一章的在线 softmax **逐行翻译**成 `flash_attention_torch`：三个运行状态 + 一个 K 块循环 + 四行更新；
> - 搞懂因果 mask 在分块下的处理：`q_pos` / `k_pos` 的广播比较，以及"整块全被遮掉"时状态为什么安然无恙；
> - 讲读与朴素版对拍的三个测试（含**块不整除**的刁难情形），跑绿本周前三个测试。

---

## 3.1 全景：一张"扫描地图"

上一章解决了数学，这一章把它变成代码。先把"分块扫描"的全景图钉在脑子里：

![FlashAttention：按块扫描分数矩阵（因果 mask）](../../figures/out/w12d1_flash_tiling.png)

读图三个要点：

1. **块而非元素**：$N \times N$ 的分数矩阵被切成小方块（图中 $8 \times 8$ 个块）。行方向是 Q 块（决定输出），列方向是 K 块（被扫的对象）；
2. **扫描顺序**：块里的数字 = 扫描顺序——按 Q 块逐行，行内从左到右扫 K 块。每扫一块，就用上一章的四行公式更新一次 $m$ / $l$ / $O$；
3. **因果红利**：斜线块是对角线右上方的"未来"，被因果 mask 挡死，**连算都不用算**——第 1 章说过，朴素版里 mask 不省显存不省访存，而分块版能真正把这一半跳过。

> 💡 **你可能会问：本章的 PyTorch 版也会跳过斜线块吗？**
>
> 坦白说：**不会**。PyTorch 版为了结构简单，循环会扫过**所有** K 块，被遮的块算出来后整行是 $-\infty$，乘进状态等于没算（3.4 节细说）——结果正确，但白算了一半。它省的是**显存**（不造 $N \times N$ 矩阵），不省**计算**。真正的"跳过"要等下一章 Triton 版：一个 program 管一个 Q 块，K 循环只扫到对角线。先学算法，再学加速。

---

## 3.2 函数骨架与三个状态的初始化

打开战场 `llmlab/flash_attention.py`，第一个函数。先对照参考答案（`reference/flash_attention.py`）看前半段：

```python
def flash_attention_torch(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor,
                          block_size: int = 32, causal: bool = True) -> torch.Tensor:
    """分块在线 softmax 注意力（PyTorch 版，帮助理解算法）。"""
    d = Q.shape[-1]
    M, N = Q.shape[-2], K.shape[-2]
    scale = 1.0 / math.sqrt(d)
    m = torch.full(Q.shape[:-1], float("-inf"), device=Q.device, dtype=Q.dtype)  # (..., M)
    l = torch.zeros(Q.shape[:-1], device=Q.device, dtype=Q.dtype)
    O = torch.zeros(*Q.shape[:-1], V.shape[-1], device=Q.device, dtype=Q.dtype)
    q_pos = torch.arange(M, device=Q.device)
```

逐行讲：

1. **`Q: (..., M, d)`，注意开头的 `...`**：Q 可以是 `(M, d)`，也可以带任意个 batch 维（比如 `(B, M, d)`、`(B, H, M, d)`）。所有代码用 `...` 索引（Python 的 Ellipsis，意思是"前面所有维度原样保留"），batch 维自动跟着走，不用写循环。
2. **`d = Q.shape[-1]`、`M, N = Q.shape[-2], K.shape[-2]`**：$d$ 是 head 维度，$M$ 是 query 数，$N$ 是 key 数。注意 $M$ 和 $N$ **可以不相等**（比如解码时 1 个 query 对 1000 个 key）——所以代码里两个字母分得清清楚楚。
3. **`scale = 1.0 / math.sqrt(d)`**：Week 6 的 $\sqrt{d}$ 缩放，老朋友了。
4. **三个运行状态**——上一章的主角，现在的形状要想清楚：
   - `m = torch.full(Q.shape[:-1], float("-inf"))`：`Q.shape[:-1]` 是"Q 去掉最后一维"，即 $(\ldots, M)$——**每个 query 行一个基准**，初值 $-\infty$（上一章💡盒子说过：让第一块自动清场）；
   - `l = torch.zeros(...)`：每行一个分母，初值 0；
   - `O = torch.zeros(*Q.shape[:-1], V.shape[-1])`：每行一个 $d_v$ 维向量，初值全 0。注意 `V.shape[-1]` 是 $d_v$——**$d_v$ 可以不等于 $d$**（测试里就有 $d = 16$、$d_v = 8$ 的情形），不能偷懒写 `d`。开头的 `*` 是 Python 的解包：`torch.zeros(*(2, 33), 8)` 等价于 `torch.zeros(2, 33, 8)`；
   - 三个都带 `device=Q.device, dtype=Q.dtype`：Q 在哪它们在哪（Mac 上 CPU，GPU 上 CUDA），dtype 跟输入走。
5. **`q_pos = torch.arange(M)`**：`[0, 1, ..., M-1]`，每个 query 行的位置编号——因果 mask 要用，3.4 节登场。

> ⚠️ **易踩坑：形状的连锁反应。** `m` / `l` 是 $(\ldots, M)$，`O` 是 $(\ldots, M, d_v)$，差着一维。后面更新 `O` 时，`alpha` 必须 `unsqueeze(-1)` 才能广播（上一章练习 3）；更新 `l` 时不用。写代码时如果报广播错，九成是这里漏了 `unsqueeze`。

---

## 3.3 循环体（上）：切块、算分、分块因果 mask

```python
    for start in range(0, N, block_size):
        Kb = K[..., start:start + block_size, :]        # (..., bs, d)
        Vb = V[..., start:start + block_size, :]        # (..., bs, d_v)
        S = Q @ Kb.transpose(-2, -1) * scale            # (..., M, bs)
        if causal:
            k_pos = start + torch.arange(Kb.shape[-2], device=Q.device)
            S = S.masked_fill(q_pos[:, None] < k_pos[None, :], float("-inf"))
```

1. **`for start in range(0, N, block_size)`**：K 块循环。`start` 依次取 0, 32, 64, ……每次切一块。$N$ 不整除 `block_size` 时，最后一块不满——Python 切片 `start:start + block_size` 越界部分自动截断，`Kb` 会小一点，**不用特判**（测试 `test_flash_torch_non_causal` 专门用 $N = 20$、块 7 来刁难这一点）。
2. **`S = Q @ Kb.transpose(-2, -1) * scale`**：这一块分数。`transpose(-2, -1)` 交换最后两维（Week 6 见过），$(\ldots, M, d) @ (\ldots, d, bs) \to (\ldots, M, bs)$。注意 $S$ 的"块宽" `bs` 跟着 `Kb` 走，最后一块不满时自动变窄。
3. **分块因果 mask**——本章唯一的新技巧，值得慢慢看：
   - `k_pos = start + torch.arange(Kb.shape[-2])`：这一块每个 key 的**全局位置**。`torch.arange(Kb.shape[-2])` 是块内编号 `[0, 1, ..., bs-1]`，加上块起点 `start` 就是全局编号。这里用 `Kb.shape[-2]` 而不是 `block_size`，还是为了照顾"最后一块不满"；
   - `q_pos[:, None] < k_pos[None, :]`：广播比较（Week 1 的手艺）。`q_pos[:, None]` 是列向量 $(M, 1)$，`k_pos[None, :]` 是行向量 $(1, bs)$，一比就得到 $(M, bs)$ 的布尔矩阵——**"query 位置 < key 位置"即"这个 key 在未来"**；
   - `masked_fill(..., float("-inf"))`：未来列置 $-\infty$。和朴素版一模一样的语义，只是每次只遮一小块。

对照 Week 6 的整版 mask（`torch.tril` 造 $N \times N$ 下三角），分块版**不造任何大矩阵**：布尔矩阵只有 $M \times bs$。

> 💡 **你可能会问：$-\infty$ 的列进了 exp 会变成什么？**
>
> $e^{-\infty - m_{\text{new}}} = 0$——未来位置的权重干干净净是 0，和朴素版完全一致。而且因果时每一行至少能看到自己（位置 $i$ 的 query 能看到 key $i$），不会出现"整行全 $-\infty$ 导致 $l = 0$ 除零"的情况——这正是第 2 章💡盒子里的保命符。

---

## 3.4 循环体（下）：四行更新 + 收尾

上半段备好了这一块的 $S$，下半段就是第 2 章四行公式的**逐行翻译**——对照着看，几乎是抄公式：

| 公式（第 2 章） | 代码 |
|---|---|
| $m_{\text{new}} = \max(m, \text{rowmax}(S_j))$ | `m_new = torch.maximum(m, S.max(dim=-1).values)` |
| $P = e^{S_j - m_{\text{new}}}$ | `P = (S - m_new.unsqueeze(-1)).exp()` |
| $l \leftarrow l \cdot \alpha + \text{rowsum}(P)$ | `l = l * alpha + P.sum(dim=-1)` |
| $O \leftarrow O \cdot \alpha + P V_j$ | `O = O * alpha.unsqueeze(-1) + P @ Vb` |

代码全文（含 $\alpha$ 和基准更新）：

```python
        m_new = torch.maximum(m, S.max(dim=-1).values)
        P = (S - m_new.unsqueeze(-1)).exp()
        alpha = (m - m_new).exp()
        l = l * alpha + P.sum(dim=-1)
        O = O * alpha.unsqueeze(-1) + P @ Vb
        m = m_new
    return O / l.unsqueeze(-1)
```

逐行讲：

1. **`m_new = torch.maximum(m, S.max(dim=-1).values)`**：`S.max(dim=-1)` 沿最后一维取行最大值，返回 `(values, indices)` 二元组，`.values` 取值（形状 $(\ldots, M)$）；`torch.maximum` 是**逐元素**取大（别和 `torch.max` 搞混：`maximum` 比两个同形状张量的每个位置，`max` 是归约）。旧基准 vs 本块行最大值，逐行取大——换基准。
2. **`P = (S - m_new.unsqueeze(-1)).exp()`**：$m_{\text{new}}$ 是 $(\ldots, M)$，要减到 $S$ 的每一行上，`unsqueeze(-1)` 补成 $(\ldots, M, 1)$ 再广播。$P$ 就是这一块未归一化的注意力权重。
3. **`alpha = (m - m_new).exp()`**：$\alpha = e^{m_{\text{old}} - m_{\text{new}}}$，一行写完。**顺序敏感**：必须先算 `P`（用新基准）、再算 `alpha`（用旧基准 `m`），最后才能把 `m` 覆盖成 `m_new`——把 `m = m_new` 挪到前面，`alpha` 就恒等于 1 了，结果全错。
4. **`l = l * alpha + P.sum(dim=-1)`**：旧分母折算 + 新块行和。形状都是 $(\ldots, M)$，直接乘加。
5. **`O = O * alpha.unsqueeze(-1) + P @ Vb`**：旧输出折算（`alpha` 补维广播到 $d_v$）+ 新块贡献 $P V_b$：$(\ldots, M, bs) @ (\ldots, bs, d_v) \to (\ldots, M, d_v)$。
6. **`m = m_new`**：基准入账，迎接下一块。
7. **循环结束后 `return O / l.unsqueeze(-1)`**：$O$ 是"加权和"、$l$ 是"权重和"，一除才是真正的加权平均（softmax 归一化）。`l` 补维广播到 $d_v$。

还剩一个悬案：3.1 节说 PyTorch 版**不跳过**被遮的块，那些"整块全是 $-\infty$"的块（因果时严格在对角线右上方的块）扫进去会发生什么？走一遍：行最大值是 $-\infty$，所以 `m_new = maximum(m, -inf) = m` 基准不动；`P = exp(-inf - m) = 0`；`alpha = exp(m - m) = 1`；`l` 加 0、`O` 加 0——**状态分毫不动，只是白算一趟**。正确性无损，这就是它敢不跳过的底气。

> ⚠️ **易踩坑：$-\infty$ 的连锁反应。** 上面能安然无恙，前提是**基准 $m$ 已经是有限值**。如果某一行扫到全 $-\infty$ 块时 $m$ 还是 $-\infty$，就会算出 `alpha = exp(-inf - (-inf)) = exp(nan) = nan`，状态瞬间污染。本函数里这不会发生（从左往右扫，第一块就含 key 0，所有行都能看见它，`m` 立刻变有限），但如果你改成"从右往左扫"之类的怪顺序就会踩中。记住：**第一块必须让每个行都见到至少一个合法分数**。

> 📌 **AI 联系：** 这个函数就是 FlashAttention 论文 Algorithm 1 的"学术直白版"——结构、公式、连变量名（$m$、$l$、$O$）都一一对应。把它读懂，论文那一页 pseudo-code 你就已经会了。它也常出现在面试里："手写一个不占 $O(N^2)$ 显存的注意力"——你下周就能默写。

---

## 3.5 测试讲读：和朴素版对拍

打开 `tests/test_w12_flash.py`，前三个测试考的就是这个函数。本周测试的"裁判"是文件开头的 `_naive_attention`（第 1 章复习过的朴素版）——**你的实现和它逐元素对拍**，这就是"数学上严格相等"最直接的证据。

**① 因果对拍（`test_flash_torch_matches_naive_causal`）**

```python
torch.manual_seed(0)
Q = torch.randn(2, 33, 16)   # batch=2，M=33，d=16
K = torch.randn(2, 33, 16)
V = torch.randn(2, 33, 8)    # 注意：d_v=8 ≠ d
out = fa.flash_attention_torch(Q, K, V, block_size=16, causal=True)
ref = _naive_attention(Q, K, V, causal=True)
assert torch.allclose(out, ref, atol=1e-5)
```

三个机关：`batch = 2`（考 `...` 维）；$M = 33$ 不是块 16 的整数倍（考截断）；$d_v = 8 \neq d = 16$（考 `O` 的最后一维用没用对）。`atol=1e-5`：分块重排了加法顺序，浮点结果和朴素版会有 $10^{-6}$ 量级的差异——**不是 bug，是浮点加法的结合律不精确成立**（Week 10 聊过浮点的脾气）。

**② 非因果 + 块不整除（`test_flash_torch_non_causal`）**

```python
out = fa.flash_attention_torch(Q, K, V, block_size=7, causal=False)  # N=20，块 7
```

$20 = 2 \times 7 + 6$：三块，最后一块只有 6 列。这个测试就是 3.3 节"`Kb.shape[-2]` 而不是 `block_size`"存在的理由——写错的人这里必挂。

**③ 稍长序列（`test_flash_torch_saves_memory`）**：$N = 128$、块 32，因果。跑完且对拍通过即可——它用行为代替显存审计：能分块算对长序列，说明你没偷偷造 $N \times N$。

跑测试（sync 到 GPU 服务器后）：

```bash
bash scripts/gpu_pytest.sh w12
```

> 📌 **划重点：** `flash_attention_torch` = 三个状态（`m`/`l`/`O`，共 $O(Md)$）+ K 块循环 + 四行更新（第 2 章公式的逐行翻译）。因果 mask 分块处理：`q_pos[:, None] < k_pos[None, :]` 广播比较置 $-\infty$；全遮块扫进去也无害（$\alpha = 1$、$P = 0$）。它不省计算（Python 循环 + 全扫），但显存从 $O(N^2)$ 降到 $O(Nd)$，且结果与朴素版对拍到 $10^{-5}$。

---

## 动手练习

1. 实现 `llmlab/flash_attention.py` 的 `flash_attention_torch`（对着 3.3、3.4 节自己写，别直接抄参考答案），sync 后跑 `bash scripts/gpu_pytest.sh w12`，确认 `test_flash_torch_*` 三个测试绿（Triton 的两个还红，是下一章的课表）。
2. 纸笔题：$M = N = 64$、`block_size = 16`、因果。第 0 行 query（`q_pos = 0`）在 4 次循环中，有几次看到的 $S$ 行是"全 $-\infty$"？这些块对 `m`、`l`、`O` 三个状态分别产生了什么影响？
3. 思考题：PyTorch 版的循环对所有 Q 行**共享**，所以无法"每行扫到自己对角线就停"。要真正吃到图 `w12d1_flash_tiling.png` 里"跳过斜线块"的红利，得把"一个 Q 块"变成一个独立执行的单位，各自决定自己的循环上界。什么工具能做到这件事？（提示：Week 11）

## 参考答案

第 1 题实现见 `reference/flash_attention.py` 的 `flash_attention_torch`（卡住 20 分钟再看；看完合上书，对着第 2 章的公式自己重写一遍）。

第 2 题：第 0 行只能看到 key 0。块 0（key 0–15）含 key 0，正常；块 1、2、3（key 16–63）对第 0 行全是 $-\infty$，共 **3 次**全遮。这些块扫进去：`m` 不变（`maximum(m, -inf) = m`），`alpha = 1`，`P` 全 0，所以 `l`、`O` 也原封不动——白算三趟，结果无损。

第 3 题：把每个 Q 块交给一个独立的 **GPU program**（Triton kernel），循环上界由自己的 `program_id` 算出来：因果时只扫到 `(pid_m + 1) * BLOCK_M`。这正是下一章的 `_flash_fwd_kernel`。

---

算法已经完整、正确、省显存——但它还跑在 Python 循环里，不快。下一章把它搬进 Triton kernel：一个 program 管一个 Q 块、K 循环只扫到对角线、矩阵乘走 `tl.dot`，真正的 FlashAttention 登场。

👉 **[第 4 章：Triton 版 FlashAttention](./04-Triton版FlashAttention.md)**

# 第 3 章：第二个 kernel——按行 softmax

> 本章你将：
> - 把 Week 6 的数值稳定 softmax 公式原封不动搬上 GPU；
> - 掌握 Triton 的第二个经典套路：**一个 program 管一整行**；
> - 学会 `other=float("-inf")` 这个精妙的 mask 填充技巧，以及 `tl.max` / `tl.sum` 归约操作；
> - 理解 `triton.next_power_of_2` 为什么必须存在，跑绿本周全部 4 个测试。

---

## 3.1 任务与复习：softmax 公式五分钟版

任务：给一个二维张量 $\mathbf{X}$（$n_{\text{rows}}$ 行 × $n_{\text{cols}}$ 列），对**每一行**独立做 softmax。这正是 attention 里的那个操作——Week 6 你亲手写过 PyTorch 版（[数值稳定的 softmax](../week06/01-数值稳定的softmax.md)），先花一分钟复习。

softmax 把一行数变成"和为 1 的概率分布"。对一行 $x_1, \dots, x_C$：

$$
\text{softmax}(x_i) = \frac{e^{x_i}}{\sum_{j=1}^{C} e^{x_j}}
$$

直接这么算有个数值炸弹：如果某个 $x_i = 1000$，$e^{1000}$ 直接溢出成 `inf`。解决办法是 Week 6 的老朋友——**先减去本行最大值**，数学上结果不变（分子分母同乘 $e^{-m}$），数值上最大只剩 $e^0 = 1$：

$$
\text{softmax}(x_i) = \frac{e^{x_i - m}}{\sum_{j=1}^{C} e^{x_j - m}}, \quad \text{其中 } m = \max_j x_j
$$

所以一行的计算分三步：**① 求行最大值 $m$ → ② 每个元素减 $m$ 再取 $e$ 的指数 → ③ 除以指数和。** 记住这三步，本周第二张图和 kernel 代码都是它的直译。

---

## 3.2 分工设计：一个 program 管一整行

上一章的分工是"一个 program 管 1024 个元素"。softmax 能照搬吗？

不能。障碍在"**归约**"：求行最大值、求行和，都需要**看到一整行**才能算。如果一行被切给好几个 program，它们就得互相通信（"你那半截的最大值是多少？"）——而第 1 章说过，Block 之间默认不能通信，硬要做就得写回显存再启动第二轮 kernel，麻烦又慢。

换个角度看，行与行之间倒是**完全独立**的：第 0 行的 softmax 和第 5 行毫无关系。于是正确的分工几乎是自己跳出来的：

> **一个 program 负责一整行：把整行读进来，在一个 program 内部完成"减最大值、取指数、归一化"三步，写回去。**

看本周第二张图，左边是分工、右边是行内三步：

![Triton 按行 softmax：每个 program 读入一整行](../../figures/out/w11d2_softmax_kernel.png)

4 行的矩阵派 4 个 program，每个 program 把自己那行**整行读入 SRAM**（图中间的箭头），然后在行内独立走 ①②③。这和上一章是同一个心法——"一个 program 管一块数据"——只是"块"从"一段元素"升级成了"一整行"，kernel 内部也第一次出现了**归约（reduction）**：从一堆数里算出一个汇总值（最大值、和）。

> 💡 **你可能会问：一行有几千列，一个 program 读得下吗？**
>
> 读得下。SRAM 每个 SM 有一两百 KB，一行 4096 个 float32 才 16 KB，绰绰有余。这也是本 kernel 的**适用边界**：列数不能超过一个 program 的装载能力（真实工程里超长行要分块 + 在线归约，那正是 Week 12 在线 softmax 的前奏，这里先不管）。

---

## 3.3 kernel 逐行讲

参考答案（`reference/triton_kernels.py`）全文：

```python
@triton.jit
def _softmax_kernel(x_ptr, out_ptr, n_cols, BLOCK_SIZE: tl.constexpr):
    """一个 program 处理一行：整行读进 SRAM → 减最大值 → exp → 归一化 → 写回。"""
    row = tl.program_id(axis=0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols
    x = tl.load(x_ptr + row * n_cols + cols, mask=mask, other=float("-inf"))
    x = x - tl.max(x, axis=0)
    ex = tl.exp(x)
    out = ex / tl.sum(ex, axis=0)
    tl.store(out_ptr + row * n_cols + cols, out, mask=mask)
```

上半段是老朋友，下半段是新内容。

### 第 1~3 行：编号、列下标、掩码

- `row = tl.program_id(axis=0)`：这次 program 编号直接就是**行号**——派了多少个 program，就有多少行（启动器里 grid 就是 `(n_rows,)`）。
- `cols = tl.arange(0, BLOCK_SIZE)`：列下标 `[0, 1, ..., BLOCK_SIZE-1]`。注意这次**不用** `pid * BLOCK_SIZE`——因为每个 program 要的是整行的**所有列**，从第 0 列开始。
- `mask = cols < n_cols`：哪些列是合法的。为什么需要？因为 `BLOCK_SIZE` 必须是 2 的幂（3.4 节讲），而实际列数 `n_cols` 不一定是——比如测试里的 100 列，会配 `BLOCK_SIZE = 128`，多出来的 28 个下标越界，得 mask 掉。

### 第 4 行：整行读入 + 本章最精妙的一个参数

```python
x = tl.load(x_ptr + row * n_cols + cols, mask=mask, other=float("-inf"))
```

地址算术 `row * n_cols + cols` 值得停下来看一眼：张量在显存里是**按行摊平**的一维数组（连续张量），第 `row` 行第 `col` 列的元素，就躺在"起始地址 + row × 每行长度 + col"处。这就是二维张量的"门牌号公式"——Week 12 的 FlashAttention 里到处都是它的加强版。

重点是最后的 **`other=float("-inf")`**。上一章的 `tl.load` 没有它：被 mask 掉的位置读出的是不确定值，但反正不会写回去，无所谓。这一章**有所谓**——因为接下来要做归约：

- `tl.max` 会把**整个向量**（包括被 mask 的位置）扫一遍求最大值；
- `tl.sum` 会把整个向量加起来。

如果被 mask 的位置是不确定的垃圾值（比如一个巨大的数），最大值和求和就被污染了。`other=` 的意思是：**"被 mask 掉的位置，不要读显存，直接填这个值。"** 填 $-\infty$（负无穷）是精心选择的：

- 对 `tl.max`：$-\infty$ 永远不可能是最大值（只要行里有真数），**对结果零影响**；
- 减完最大值再 `tl.exp`：$e^{-\infty} = 0$，所以被 mask 的位置对 `tl.sum` 也是**零贡献**。

一个参数，同时让两个归约免疫越界垃圾。漂亮。

> ⚠️ **易踩坑：** 做归约的 kernel，`tl.load` 漏写 `other=` 是隐形炸弹：列数恰好是 2 的幂时 mask 全为 `True`，测试照过；换个列数就得出错误结果——而且不报错、不崩溃，只是数不对。测试 `test_triton_softmax_matches_torch` 故意用 64 行 × **100** 列（不是 2 的幂），就是在抓这个。

### 第 5~7 行：三步走的直译

```python
x = x - tl.max(x, axis=0)     # ① 求行最大值 m，每个元素减 m
ex = tl.exp(x)                # ② 取指数
out = ex / tl.sum(ex, axis=0) # ③ 除以指数和
```

- `tl.max(x, axis=0)`：**归约**——把向量 `x` 压成一个标量（最大值）。`axis=0` 是"沿唯一的那个轴压扁"。它和 torch 的 `x.max()` 思想一样，只是发生在 kernel 内部、SM 的 SRAM 上，快得很。
- `x - 标量`：向量减标量，广播，和 numpy 手感一致。
- `tl.exp(x)`：逐元素取 $e$ 的指数。
- `tl.sum(ex, axis=0)`：又一次归约，求指数和。
- `ex / 标量`：广播除，得到归一化结果。

和 3.1 节的公式逐步对照：`tl.max` 是 $m$，`x - m` 是平移，`tl.exp` 是 $e^{x_i - m}$，`/ tl.sum(...)` 是除以 $\sum_j e^{x_j - m}$。**一行代码对应公式里的一项，一点不多。**

### 第 8 行：写回

```python
tl.store(out_ptr + row * n_cols + cols, out, mask=mask)
```

同样的门牌号公式，同样的 mask——越界列不写。

---

## 3.4 启动器：`next_power_of_2` 登场

```python
def triton_softmax(x: torch.Tensor) -> torch.Tensor:
    """Triton 版按行 softmax（要求：二维 CUDA 张量，列数不超过 BLOCK_SIZE）。"""
    assert x.is_cuda and x.dim() == 2
    x = x.contiguous()
    n_rows, n_cols = x.shape
    BLOCK_SIZE = triton.next_power_of_2(n_cols)
    out = torch.empty_like(x)
    _softmax_kernel[(n_rows,)](x, out, n_cols, BLOCK_SIZE=BLOCK_SIZE)
    return out
```

大部分和上一章同款（检查、连续化、申请输出、发射），只有两个新面孔：

1. **`n_rows, n_cols = x.shape`**：Python 解包——`x.shape` 是二元组 `(行数, 列数)`，一行赋给两个变量。
2. **`BLOCK_SIZE = triton.next_power_of_2(n_cols)`**：**大于等于列数的最小 2 的幂**。100 列 → 128，4096 列 → 4096。

   为什么必须凑 2 的幂？因为 `tl.arange(0, BLOCK_SIZE)` 和归约操作要求长度是 2 的幂——Triton 的向量硬件操作是基于 2 的幂宽度优化的。多出来的位置怎么办？就是 3.3 节那套：mask + `other=-inf`，假装它们不存在。

grid 是 `(n_rows,)`：**一行一个 program**，直接写内联在启动语句里。

---

## 3.5 测试在检查什么

最后两个测试，各藏着一个考点：

```python
def test_triton_softmax_matches_torch(mod):
    _skip()
    tk = mod("triton_kernels")
    torch.manual_seed(0)
    x = torch.randn(64, 100, device="cuda")  # 列数不是 2 的幂，考验 mask
    out = tk.triton_softmax(x)
    ref = torch.softmax(x, dim=-1)
    assert torch.allclose(out, ref, atol=1e-6)
```

- **64 × 100**：列数 100 不是 2 的幂，`BLOCK_SIZE = 128`，28 个位置靠 mask + `other=-inf` 兜住——抓"漏写 other"的人；
- `torch.allclose(..., atol=1e-6)`：允许 $10^{-6}$ 的绝对误差——浮点运算顺序不同会有微小差异，不必逐位相等（和 vector add 的 `torch.equal` 要求精确相等对比着看：加法不涉及归约顺序，可以完全精确）。

```python
def test_triton_softmax_large_values(mod):
    _skip()
    tk = mod("triton_kernels")
    x = torch.full((4, 128), 1000.0, device="cuda")
    out = tk.triton_softmax(x)
    assert not torch.isnan(out).any()
    assert torch.allclose(out, torch.full((4, 128), 1 / 128, device="cuda"))
```

- **整行都是 1000.0**：专门考"减最大值"——不减的话 $e^{1000}$ 溢出、`inf / inf = nan`，第一个 assert 就挂；减了之后 $e^0 = 1$，128 个 1 平均，每格恰好 $1/128$。这个测试就是在验收 3.1 节的数值稳定技巧真的搬过来了。

写完 `_softmax_kernel` 和 `triton_softmax` 后：

```bash
make sync
bash scripts/gpu_pytest.sh w11
```

预期输出：

```text
tests/test_w11_triton.py ....                                 [100%]
4 passed
```

**四个绿灯，本周测试全绿！**

> 📌 **AI 联系：** 你刚写完的，正是 attention 里最贵的那个非线性操作的 GPU 版本。你 Week 7 的 GPT 每前向一次，就要做"层数 × 头数"次按行 softmax。而且"一个 program 管一行 + 行内归约"这个套路下周马上复用：FlashAttention 就是把"softmax + 乘 V"融合进同一个 kernel 的按行处理。

> 📌 **划重点：** 行独立 → 一个 program 管一行；整行读入靠门牌号公式 `row * n_cols + cols`；`BLOCK_SIZE` 凑 2 的幂（`next_power_of_2`），越界列用 `mask` + `other=-inf` 免疫归约；三步走 `tl.max` → `tl.exp` → `/ tl.sum` 就是数值稳定 softmax 的直译。

---

## 动手练习

1. 实现 `llmlab/triton_kernels.py` 里的 `_softmax_kernel` 和 `triton_softmax`，sync 后跑 `bash scripts/gpu_pytest.sh w11`，确认 4 个测试全绿。
2. 思考题：如果把 `other=float("-inf")` 改成 `other=0.0`，`test_triton_softmax_matches_torch`（64 × 100）会通过吗？逐步分析：`tl.max` 会被影响吗？`tl.sum` 会被影响吗？（提示：被 mask 的位置减完最大值后是 $0 - m$，取指数是 $e^{-m}$。）
3. 思考题：本 kernel 要求"一行装得进一个 program"。如果列数是 100 万，这个方案会遇到什么问题？猜猜真实的解决办法是什么方向？（一句话即可，Week 12 揭晓。）

## 参考答案

第 1 题实现见 `reference/triton_kernels.py` 的 `_softmax_kernel` 与 `triton_softmax`（卡住 20 分钟再看）。

第 2 题：**不一定挂，但结果是错的**，而且错得很隐蔽。`tl.max`：被 mask 位置填 0，若真实行里有正数，最大值不受影响（测试用 `randn`，行最大值几乎必然为正）；但 `tl.sum` 必被污染：被 mask 的 28 个位置减完最大值取指数是 $e^{-m} > 0$，指数和被多加了 $28 \times e^{-m}$——分母偏大，整行概率整体偏小，行之和不再等于 1，`allclose` 挂掉。`-inf` 之所以正确，是因为 $e^{-\infty} = 0$，对分母零贡献。

第 3 题：一行 100 万 × 4 字节 = 4 MB，远超单个 SM 的 SRAM（一两百 KB），整行读不进一个 program。方向：**分块扫描 + 边扫边维护"目前的最大值与指数和"**（在线归约），不必把整行同时拿在手里——这正是 Week 12 在线 softmax 的思想。

---

两个 kernel 都跑绿了。回到那个最实在的问题：你手写的 kernel，和 PyTorch 千锤百炼的官方实现比，到底快不快？下一章用 Week 10 的计时工具实测，顺便把本周的坑整理成一张速查表。

👉 **[第 4 章：性能对比与调试](./04-性能对比与调试.md)**

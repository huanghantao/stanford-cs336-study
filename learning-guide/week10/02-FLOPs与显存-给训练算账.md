# 第 2 章：FLOPs 与显存——给训练算账

> 本章你将：
> - 亲手推出矩阵乘的运算量公式：$(m,k) \times (k,n)$ 的矩阵乘是 $2mnk$ 次浮点运算；
> - 推出训练算力的"大模型第一公式" $C \approx 6ND$，并拿它估算真实训练的成本；
> - 算清 AdamW 的静态显存：参数 + 梯度 + 两个动量 = **4 份参数**；
> - 用**算术强度**和 **roofline 模型**判断一个操作是计算受限还是带宽受限；
> - 实现本周前 4 个函数：`matmul_flops` / `tensor_bytes` / `adamw_memory_bytes` / `arithmetic_intensity`。

---

## 2.1 为什么要算账：三个不能靠猜的问题

在掏钱租卡之前，每个训练项目都要回答三个问题：

1. **要多少运算量？** 这决定要几张卡、训几天。
2. **要多少显存？** 这决定模型放不放得进一张卡、batch 能开多大。
3. **钱花得值不值？** 同样的预算，是大模型少数据，还是小模型多数据？

这三个问题都有**解析答案**——不用跑实验，纸笔就能算。本章把前两本账算清楚（第三本账是 Week 14 Scaling Laws 的主题）。先立一个计量单位：

**FLOP（floating-point operation，浮点运算）**：一次乘、一次加各算 1 个 FLOP。一堆 FLOP 叫 FLOPs（复数，注意小写 s 只是复数），是"运算总量"；而上一章的 FLOPS（大写 S）是"每秒运算次数"，是速度。**FLOPs ÷ FLOPS = 秒数**——这就是"要训多久"的全部算法。

---

## 2.2 一次矩阵乘要多少 FLOPs：`matmul_flops`

打开战场 `llmlab/benchmarking.py` 的第一个函数：

```python
def matmul_flops(m: int, n: int, k: int) -> int:
    """(m,k) @ (k,n) 矩阵乘的浮点运算次数。提示：每个输出元素 k 次乘 + k 次加。"""
    raise NotImplementedError("TODO: Week 10 —— 数 FLOPs")
```

推导只要两步（$A$ 是 $(m,k)$、$B$ 是 $(k,n)$、$C = A \cdot B$ 是 $(m,n)$）：

1. **一个输出元素要几次运算？** $C_{ij}$ 是长度为 $k$ 的点积：$k$ 次乘法 + $k$ 次加法（$k$ 个乘积要加起来，严格说是 $k-1$ 次加法，但 $k$ 动辄几千，多算一次无所谓，工程上统一按 $2k$ 算）。
2. **有几个输出元素？** $m \times n$ 个。

乘起来：

$$
\text{FLOPs} = m \cdot n \cdot 2k = 2mnk
$$

参考答案（`reference/benchmarking.py`）就是这句推导的直译：

```python
def matmul_flops(m: int, n: int, k: int) -> int:
    """(m,k) @ (k,n) 矩阵乘的浮点运算次数：每个输出元素 k 次乘 + k 次加。"""
    return 2 * m * n * k
```

感受一下量级。Week 7 你的玩具 Transformer 里，一个 $1024 \times 1024$ 的权重矩阵和 1024 维的输入相乘：

$$
2 \times 1024^3 \approx 2.1 \times 10^9 \text{ FLOPs} \approx 2.1 \text{ GFLOPs}
$$

一次"小矩阵乘"就是 21 亿次运算——而训练一次 GPT 要做几万亿亿次这样的矩阵乘。这就是为什么需要 $2mnk$ 这样的公式：靠数手指是数不过来的。

---

## 2.3 训练算力第一公式：$C \approx 6ND$

现在把 $2mnk$ 滚雪球一样滚成整个训练的账。目标是这个著名公式：

$$
C \approx 6ND
$$

其中 $N$ 是模型参数量，$D$ 是训练用的 token 总数，$C$ 是训练总算力（FLOPs）。它说：**训练算力 ≈ 参数量 × token 数 × 6**。推导分三步，每步都只做"近似到数量级"的估算：

**第 1 步：前向传播，每个 token 每个参数约 2 个 FLOP。**

Transformer 的运算量大头是矩阵乘（上一章说过，90%+）。一次矩阵乘里，**权重矩阵的每个参数恰好参与一次"乘 + 加"**：比如 $y = xW$ 里，$W$ 的元素 $W_{ij}$ 只出现在 $x_i \cdot W_{ij}$ 这一项里，贡献 1 次乘 + 1 次加 = 2 FLOP。所以处理一个 token，前向 ≈ $2N$ FLOPs。

**第 2 步：反向传播 ≈ 前向的 2 倍，即 $4N$。**

为什么反向更贵？回忆 Week 1 的计算图：前向过一层 $Y = XW$ 是一次矩阵乘；反向过同一层要算**两个**梯度——对输入的梯度（$\text{d}X = \text{d}Y \cdot W^T$）和对权重的梯度（$\text{d}W = X^T \cdot \text{d}Y$），**两次矩阵乘**。所以反向 ≈ 2 × 前向 = $4N$ FLOPs/token。

**第 3 步：加起来。**

$$
C \approx \underbrace{2N}_{\text{前向}} + \underbrace{4N}_{\text{反向}} = 6N \quad \text{（每 token）} \quad\Longrightarrow\quad C \approx 6ND \quad \text{（共 } D \text{ 个 token）}
$$

> 📌 **划重点：** $C \approx 6ND$ 是整个大模型时代最重要的一个估算公式。Week 14 的 IsoFLOP 分析（"固定算力预算，模型和数据怎么配比"）整条故事线都建立在它上面——到时候你只需记得 6 = 2（前向）+ 4（反向）。

**拿它算一笔真实的账。** GPT-3 规模的训练：$N = 1750$ 亿参数，$D = 3000$ 亿 token：

$$
C \approx 6 \times 1.75 \times 10^{11} \times 3 \times 10^{11} \approx 3.2 \times 10^{23} \text{ FLOPs}
$$

一张 A800 按峰值 300 TFLOPS、实际利用率打个对折（$1.5 \times 10^{14}$ FLOPS）算：

$$
\frac{3.2 \times 10^{23}}{1.5 \times 10^{14}} \approx 2.1 \times 10^9 \text{ 秒} \approx 67 \text{ 年}
$$

**一张卡要训 67 年。** 这就是 Week 13 分布式训练存在的理由：把活分给几千张卡，67 年 ÷ 2000 张 ≈ 12 天，才可以接受。

> 💡 **你可能会问：公式里怎么没有序列长度、层数这些？注意力不是 $O(T^2)$ 吗？**
>
> 好眼力。注意力的分数矩阵确实随序列长度 $T$ 平方增长，但 $6ND$ 只数了"参数相关"的大头。当 $T$ 不太长（几千）时，注意力那点 $T^2$ 开销相比矩阵乘是小头，可以忽略；$T$ 拉到几十万的长文本场景才需要单独记账。工程上用 $6ND$ 估算，误差通常在可接受范围内。

---

## 2.4 显存账（上）：一个张量占多少字节——`tensor_bytes`

算力账完了算显存账。最小的问题：一个张量占多少字节？答案朴素得可爱——**元素个数 × 每个元素的字节数**：

```python
def tensor_bytes(shape: tuple[int, ...], dtype_bytes: int = 4) -> int:
    """一个张量占多少字节。"""
    n = 1
    for s in shape:
        n *= s
    return n * dtype_bytes
```

- `shape` 是形状元组，比如 `(2, 3)`。代码用一个循环把所有维度乘起来，得到元素总数（`(2, 3)` → 6 个元素）。
- `dtype_bytes` 是每个元素的字节数，默认 4——因为 fp32 是 32 位 = 4 字节（Week 1 说过 fp32 是"32 位浮点数"，1 字节 = 8 位）。bf16/fp16 就传 2。

测试里的例子：`tensor_bytes((1000, 1000), 4)` = $1000 \times 1000 \times 4$ = 4,000,000 字节 ≈ 4 MB。一个"千乘千"的 fp32 矩阵就要 4 MB——想象一下 $4096 \times 4096$ 的权重（67 MB）乘以几十层，显存是怎么被吃掉的。

---

## 2.5 显存账（下）：AdamW 为什么要 4 份参数——`adamw_memory_bytes`

Week 8 你亲手实现过 AdamW。回忆它更新每个参数时需要的东西：

| 要存的东西 | 哪来的 | 几份参数 |
|---|---|---|
| 参数 $\theta$ 本身 | 模型 | 1 份 |
| 梯度 $g$ | 反向传播 | 1 份 |
| 一阶动量 $m$（梯度的"惯性"） | AdamW 状态 | 1 份 |
| 二阶动量 $v$（梯度的"自适应步长"） | AdamW 状态 | 1 份 |

全是 fp32 存的话，**静态显存 = 4 × 参数量 × 4 字节**：

```python
def adamw_memory_bytes(num_params: int, dtype_bytes: int = 4) -> int:
    """AdamW 训练的"静态显存"：参数 + 梯度 + 两个动量状态 = 4 份参数。"""
    return 4 * num_params * dtype_bytes
```

测试里的例子极具冲击力：**10 亿（1B）参数的模型，光 AdamW 静态显存就是 $4 \times 10^9 \times 4 = 16$ GB。** 按这个比例放大：一个 7B 模型需要 $4 \times 7 \times 10^9 \times 4$ 字节 $= 112$ GB——**一张 80 GB 的 A800 连静态部分都装不下**，还没算激活值（前向传播的中间结果，反向时要用，也是显存大户）。

> ⚠️ **易踩坑：** "7B 模型"不等于"7 GB 显存"。推理时大约 2 字节/参数（bf16）≈ 14 GB 就能跑；但训练要 4 份 fp32 ≈ 112 GB 起步。"能推理"和"能训练"之间隔着将近一个数量级的显存——这是初学者估算显存时最常栽的坑。

> 📌 **AI 联系：** 正因为这 4 份参数太占地方，工业界发明了各种"切分"办法：Week 13 的 FSDP 把参数、梯度、优化器状态切到多张卡上；DeepSpeed 的 ZeRO 也是同一思路。你还会在招聘 JD 里看到"熟悉混合精度 + 梯度累积 + ZeRO"——说的就是怎么跟这本显存账斗智斗勇。

---

## 2.6 算术强度与 roofline：到底谁卡住你

上一章留了个尾巴：计算受限还是带宽受限，怎么**定量**判断？现在有了 FLOPs 和字节数两本账，判断只需一个除法：

**算术强度（arithmetic intensity）= 总 FLOPs ÷ 总字节数**，即"每读一个字节，做几次浮点运算"：

```python
def arithmetic_intensity(flops: int, num_bytes: int) -> float:
    """算术强度：每读一个字节做几次浮点运算。越大越"计算受限"，越小越"带宽受限"。"""
    return flops / num_bytes
```

来算两个典型例子的算术强度（fp32，4 字节/数）：

**例 1：$1024 \times 1024$ 矩阵乘。** 读 $A$、$B$、写 $C$ 共 $3 \times 1024^2$ 个数：

$$
I = \frac{2 \times 1024^3}{3 \times 1024^2 \times 4} = \frac{1024}{6} \approx 171 \text{ FLOP/byte}
$$

**例 2：逐元素加法 $a + b$（$n$ 个元素）。** 读 $2n$ 个数、写 $n$ 个数，只做 $n$ 次加法：

$$
I = \frac{n}{3n \times 4} \approx 0.08 \text{ FLOP/byte}
$$

差了 2000 多倍。怎么解读这个数？看本周的"心法图"——**roofline 模型（屋顶线模型）**：

![Roofline 模型：算力与带宽谁卡住你](../../figures/out/w10d1_roofline.png)

这张图把硬件的两条上限画在了一起（以 A800 为例）：

- **右边平顶**：峰值算力 ≈ 300 TFLOPS。再怎么优化也超不过这条"天花板"。
- **左边斜坡**：带宽 2 TB/s 撑起的上限。算术强度低时，每秒能做完的运算 = 带宽 × 算术强度，随强度线性上升。

合起来是一个"屋顶"：**可达算力 = min（峰值算力， 带宽 × 算术强度）**。两条线交会的**拐点**，算术强度 = 峰值 ÷ 带宽 ≈ $3 \times 10^{14} / 2 \times 10^{12} = 150$ FLOP/byte。于是一刀切：

- 算术强度 **> 150**：计算受限（矩阵乘在这边 ✅）。GPU 算力被榨干，想再快只能换更强的卡或用更低精度（第 4 章）。
- 算术强度 **< 150**：带宽受限（逐元素操作在这边 ❌）。核心在等数据，优化方向是**少搬数据**：融合 kernel（Week 11）、避免中间结果落 HBM（Week 12）。

> 💡 **你可能会问：矩阵乘越大，算术强度越高吗？**
>
> 对。方阵的情形 $I = 2n^3 / (12n^2) = n/6$，随 $n$ 线性增长。$n = 128$ 的小矩阵乘（$I \approx 21$）其实是带宽受限的！这也是"batch 开大一点 GPU 利用率就上去"的原因：多个小矩阵乘拼成一个大矩阵乘，算术强度水涨船高。

> 📌 **划重点：** 三本账——矩阵乘 $2mnk$、训练 $C \approx 6ND$、AdamW 4 份参数；一把尺——算术强度，大于拐点（≈150 FLOP/byte）计算受限，小于拐点带宽受限。

---

## 动手练习

1. 实现 `llmlab/benchmarking.py` 里的 `matmul_flops` / `tensor_bytes` / `adamw_memory_bytes` / `arithmetic_intensity`（各一到四行），sync 后跑 `bash scripts/gpu_pytest.sh w10`，确认 `test_matmul_flops`、`test_tensor_bytes`、`test_adamw_memory_bytes`、`test_arithmetic_intensity` 四个测试变绿。
2. 纸笔题：用 $C \approx 6ND$ 估算你 Week 9 的玩具训练——模型约 3000 万参数（$N = 3 \times 10^7$），训了 1 亿 token（$D = 10^8$）。总 FLOPs 是多少？按 A800 实际 $1.5 \times 10^{14}$ FLOPS 算要几秒？和你当时的实际训练时间对得上吗（同一量级即可）？
3. 纸笔题：一个 13B 模型用 fp32 + AdamW 训练，静态显存多少 GB？一张 80 GB 的卡装得下吗？如果把优化器状态和参数都换成 bf16（2 字节），呢？

## 参考答案

第 1 题实现见 `reference/benchmarking.py` 同名函数（卡住 20 分钟再看，看完合上书自己重写）。

第 2 题：$C \approx 6 \times 3 \times 10^7 \times 10^8 = 1.8 \times 10^{16}$ FLOPs；$1.8 \times 10^{16} / 1.5 \times 10^{14} = 120$ 秒 ≈ 2 分钟——和"玩具模型几分钟训完"的经验同一量级（实际还有激活、注意力、kernel 启动等开销，会再慢一些）。

第 3 题：fp32 静态显存 = $4 \times 1.3 \times 10^{10} \times 4 = 208$ GB，一张 80 GB 装不下，至少要 3 张（还得留地方给激活）。全换 bf16 减半到 104 GB，还是装不下——这就是为什么 13B 级别的训练必须上分布式（Week 13）或混合精度 + 状态切分的组合拳。

---

账本会算了：一次矩阵乘几次运算、一次训练多少 FLOPs、AdamW 占多少显存、谁是瓶颈。但"账本"是预测，"真相"要实测——下一章学习怎么正确地给 GPU 程序计时，并用 profiler 把瓶颈揪出来。

👉 **[第 3 章：性能剖析——找到瓶颈](./03-性能剖析-找到瓶颈.md)**

# 第 4 章：真实 RoPE——多维多频率

> 本章你将：
> - 复习 matrix-intuition W6D5 的玩具版 RoPE：2D 旋转编码位置、点积只依赖相对位置；
> - 看懂真实版的两大升级：$d$ 维向量**两两配对**、每对用**不同频率** $\theta^{-2i/d}$ 旋转；
> - 学会"查表法"预计算 cos/sin，认识 `register_buffer`——不是参数但跟着模型走；
> - 亲手实现 `RotaryPositionalEmbedding`，把本周 12 个测试全部跑绿。

---

## 4.1 先看清要解决的问题：注意力是"脸盲"的

把第 2 章的注意力公式盯一会儿：$\text{softmax}(QK^T/\sqrt{d})V$。假设我把输入序列的词序打乱——"小猫追蝴蝶"变成"蝶蝴追猫小"——会发生什么？Q、K、V 里的向量还是那几个，只是换了行；算出来的分数矩阵也还是那几个数，只是换了行列。**注意力对词序完全不敏感**：它看到的是"一袋向量"，不是"一串向量"。

但语言里顺序就是意义："猫追蝴蝶"和"蝴蝶追猫"是两回事。所以必须想办法把**位置信息**注入向量，让"第 3 个位置的猫"和"第 7 个位置的猫"成为不同的向量。这就是**位置编码（positional encoding）**要干的事。

---

## 4.2 复习玩具版：2D 旋转与相对位置（matrix-intuition W6D5）

你在 matrix-intuition W6D5 已经玩过 RoPE（Rotary Positional Embedding，旋转位置编码）的核心思想。回忆三句话：

1. **把向量按位置旋转。** 位置 $m$ 的向量，逆时针转 $m \cdot \theta$ 度。位置不同，转的角度不同——向量还是原来那个"意思"，但朝向里刻上了"我站在第几号位"。
2. **旋转是线性变换**，就是乘一个旋转矩阵：

$$
R(\varphi) = \begin{bmatrix} \cos\varphi & -\sin\varphi \\\\ \sin\varphi & \cos\varphi \end{bmatrix}
$$

它作用在 2D 向量 $(x, y)$ 上，把它逆时针转 $\varphi$ 弧度，**长度不变**（旋转不拉伸）。
3. **最美的性质：点积只依赖相对位置。** 位置 $m$ 的 query 转完是 $R_m q$，位置 $n$ 的 key 转完是 $R_n k$，它们的点积：

$$
(R_m q) \cdot (R_n k) = q^T R_m^T R_n \, k = q^T R_{n-m} \, k
$$

关键一步：旋转矩阵的转置 = 反方向转（$R_m^T = R_{-m}$），两次旋转复合 = 角度相加（$R_{-m} R_n = R_{n-m}$）。所以**点积里绝对位置 $m$、$n$ 消掉了，只剩差值 $n - m$**——"两个词隔多远"，而不是"各站在哪"。这正是我们想要的：语言的规律大多是相对的（"的"后面 1-2 个词内常跟名词），模型应该对"距离"敏感，而不是对"第 573 号位"敏感。

玩具版到此为止——它只能处理 **2 维**向量。真实模型里每个注意力头的维度是 64、128，怎么旋？

---

## 4.3 真实版升级一：$d$ 维两两配对

答案简单得可爱：**不会旋转高维，就把它拆成很多个 2D 来旋。** $d$ 维向量切成 $d/2$ 对：第 0、1 维是一对，第 2、3 维是一对，以此类推。每一对独立地做 2D 旋转，互不干扰。

用矩阵的眼光看，真实 RoPE 的旋转矩阵是一个**分块对角阵**——对角线上排着 $d/2$ 个 $2 \times 2$ 的小旋转矩阵，其余全是 0。而代码里根本不用真的造这个大矩阵：把向量的偶数维、奇数维分别抽出来，按对算两行公式再拼回去就行（4.5 节逐行讲）。

---

## 4.4 真实版升级二：每对维度用不同频率

如果所有对都按同一个角速度转，$d$ 维和 2D 没有本质区别——浪费。真实 RoPE 给**第 $i$ 对维度**配的角频率是：

$$
\omega_i = \theta^{-2i/d}, \quad i = 0, 1, \dots, d/2 - 1
$$

位置 $\text{pos}$ 在第 $i$ 对上转的角度就是 $\text{pos} \cdot \omega_i$。$\theta$ 是个大的基准数（经典取值 10000），于是：

- $i = 0$：$\omega_0 = \theta^0 = 1$——每走一步转 1 弧度，**转得飞快**；
- $i$ 越大：$\theta^{-2i/d}$ 指数级变小——越靠后的对，**转得越慢**，最后一对几乎不动。

![RoPE：越靠后的维度对，旋转频率越低](../../figures/out/w06d2_rope_pairs.png)

对照图看（图中画了一个玩具 6 维向量的 3 对，位置 0 到 3）：

- **左图 pair 0（高频）**：位置 0、1、2、3 的箭头散得很开——邻近位置的差异被放得很大，擅长区分"紧挨着的词"；
- **中图 pair 1（慢 100 倍）**：四个位置的箭头挤在一起——对短距离不敏感，但能平稳地标记长程位置；
- **右图 pair 2（慢 10000 倍）**：几乎完全重合——管的是"超长距离"的粗刻度。

这个设计和**钟表**一模一样：秒针转得快管精度，分针慢管中程，时针更慢管长程——三根针合起来，任何时刻都有唯一读数。多频率的组合让模型同时拥有"近视"和"远视"：近处的词靠高频对区分，远处的大结构靠低频对把握。而且 4.2 节推导相对位置性质时只用到了"旋转复合 = 角度相加"，**每对频率不同丝毫不影响结论**——每一对的点积都只看 $n - m$，加起来还是只看 $n - m$。

> 💡 **你可能会问：为什么频率按 $\theta^{-2i/d}$ 这个怪公式衰减？**
>
> 拆一下：$\omega_i = \theta^{-2i/d} = \big(\theta^{2/d}\big)^{-i}$——从 pair 0 到 pair $d/2-1$，频率按**等比数列**从 1 衰减到 $\theta^{-1}$（比如 $\theta = 10000$ 时最慢那对每步只转 $1/10000$ 弧度）。等比衰减 = 对数均匀分布，和钟表的"每根针慢固定倍数"同理。这个公式是 RoPE 论文的原配，Llama 系列至今在用（只是把 $\theta$ 调得更大了）。

> 📌 **AI 联系：** RoPE 是现在开源大模型的事实标准：Llama、Qwen、Mistral 全部用它。你此刻实现的这个类，和它们源码里的 `RotaryEmbedding` 在数学上是同一个东西。Week 7 你会看到它只涂在 **Q 和 K** 上（V 不涂）——因为位置信息只需要影响"谁看谁多少"的点积，不需要污染被搬运的内容。

---

## 4.5 工程细节：预计算查表 + `register_buffer`

**查表法。** 观察一下：cos/sin 的取值只取决于（位置，频率对）这两个离散变量——位置最多 `max_seq_len` 个，频率对固定 $d/2$ 个。那就在**构造时**把整张 `max_seq_len × d/2` 的 cos 表、sin 表算好存起来，前向时按位置**查表**，一次三角函数都不用现算。

**`register_buffer` 是什么。** 这两张表存哪？它们有个尴尬的身份：不是参数（不需要训练、不用算梯度），但又属于这个模块——模型搬到 GPU 时它们得跟着搬，模型存盘时最好别落下。PyTorch 为此准备了**缓冲区（buffer）**：

```python
self.register_buffer("cos", angles.cos(), persistent=False)
```

读作："把 `angles.cos()` 注册成名叫 `cos` 的缓冲区"。之后它就能用 `self.cos` 访问，并且**跟着模块走**——调用 `model.to("cuda")` 时所有 buffer 自动上 GPU。`persistent=False` 的意思是"存盘（state_dict）时不带上它"——反正知道 $\theta$、$d$、$max\_seq\_len$ 三个配置就能重建，没必要占磁盘。

对比一下三种"模块里的东西"：

| | `nn.Parameter`（参数） | buffer（缓冲区） | 普通属性 |
|---|---|---|---|
| 算梯度/被训练 | 是 | 否 | 否 |
| `model.to(cuda)` 跟着搬 | 是 | 是 | **否**（坑！） |
| 典型住户 | Linear 的权重 | RoPE 的 cos/sin 表 | `self.d_k` 这种配置数 |

如果把 cos 表存成普通属性（`self.cos = ...`），代码在 CPU 上能跑，一上 GPU 就报"两个张量不在同一设备"——表留在 CPU，输入在 CUDA。Week 1 第 5 章的"跨设备运算直接报错"在这里等着你，`register_buffer` 就是标准解法。

---

## 4.6 写代码：`RotaryPositionalEmbedding`

参考答案（`reference/attention.py`）分两段，先构造：

```python
def __init__(self, theta: float, d_k: int, max_seq_len: int):
    super().__init__()
    assert d_k % 2 == 0, "RoPE 要求维度是偶数（两两配对）"
    self.theta = theta
    self.d_k = d_k
    self.max_seq_len = max_seq_len
    # 频率：inv_freq[i] = θ^(-2i/d)，i = 0..d/2-1
    inv_freq = 1.0 / (theta ** (torch.arange(0, d_k, 2).float() / d_k))
    # 角度表：angles[pos, i] = pos * inv_freq[i]
    angles = torch.outer(torch.arange(max_seq_len).float(), inv_freq)
    self.register_buffer("cos", angles.cos(), persistent=False)
    self.register_buffer("sin", angles.sin(), persistent=False)
```

逐行讲新的 API：

1. **`torch.arange(0, d_k, 2)`**：造等差序列 `[0, 2, 4, ..., d_k-2]`——正好是 $2i$（$i = 0 \dots d/2-1$），长度 $d/2$。`.float()` 把整数张量转成浮点（幂运算要浮点）。
2. **`theta ** (torch.arange(...) / d_k)`**：Python 的 `**` 是幂运算，标量对张量逐元素求幂，得到 $\theta^{2i/d}$；再用 `1.0 /` 取倒数，得到 $\omega_i = \theta^{-2i/d}$。
3. **`torch.outer(a, b)`**：**外积**——`a` 长 $m$、`b` 长 $n$，结果 $(m, n)$，第 $(p, i)$ 格 = $a_p \times b_i$。这里就是 $\text{angles}[\text{pos}, i] = \text{pos} \times \omega_i$：每个位置、每个频率对的角度，一张表全齐。
4. **注册 cos/sin 两张表**，形状都是 $(\text{max\_seq\_len}, d/2)$。

再是前向：

```python
def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
    cos = self.cos[token_positions]  # (..., seq, d/2)
    sin = self.sin[token_positions]
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    # 旋转矩阵 [[cos, -sin], [sin, cos]] 作用在每一对 (even, odd) 上
    out_even = x_even * cos - x_odd * sin
    out_odd = x_even * sin + x_odd * cos
    # 交错拼回去：(e0, o0, e1, o1, ...)
    out = torch.stack([out_even, out_odd], dim=-1)
    return out.flatten(-2)
```

逐行讲：

1. **`self.cos[token_positions]`**：查表。`token_positions` 是形状 `(..., seq)` 的整数张量（每个位置的编号），用它索引表，得到每个位置对应的 $d/2$ 个 cos 值——这用的是 Week 5 Embedding 同款"整数索引 = 查表"魔法，且自动广播到任意前置维度。
2. **`x[..., 0::2]`**：**步长切片**。`0::2` 读作"从 0 开始、每隔 2 个取一个"，即下标 0, 2, 4, ...（所有偶数维）；`1::2` 则是 1, 3, 5, ...（所有奇数维）。前面的 `...` 是省略号写法，表示"前面的维度原样保留，我只动最后一维"。切完，`x_even` 的第 $i$ 个元素和 `x_odd` 的第 $i$ 个元素正好配成第 $i$ 对。
3. **两行旋转公式**，就是 4.2 节的旋转矩阵展开：

$$
\begin{aligned}
\text{out\_even} &= x_{\text{even}} \cos\varphi - x_{\text{odd}} \sin\varphi \\\\
\text{out\_odd} &= x_{\text{even}} \sin\varphi + x_{\text{odd}} \cos\varphi
\end{aligned}
$$

每一对的 $\varphi$ 不同（cos/sin 是按对查出来的），逐元素乘法自动把"每对用自己的角度"做对。
4. **`torch.stack([out_even, out_odd], dim=-1)`**：把两个 `(..., seq, d/2)` 的张量沿**新开的最后一维**摞起来，变成 `(..., seq, d/2, 2)`——每对的偶数、奇数结果相邻排好。
5. **`.flatten(-2)`**：把最后两维压平回 `(..., seq, d)`。因为摞的时候偶/奇相邻，压平后正好**交错排列**：$(e_0, o_0, e_1, o_1, \dots)$——和切片前的维度顺序严丝合缝地对应上。

> ⚠️ **易踩坑：** 配对方式有约定：本实现（和 CS336 作业一致）是**相邻配对**（0 配 1、2 配 3……）。Llama 的官方实现用的是"前半配后半"（0 配 $d/2$、1 配 $d/2+1$……）。两种都是合法的 RoPE，数学性质一样，但**不能混用**——切片怎么切、拼回怎么拼，必须前后一致，否则测试 `test_rope_hand_computed_pair` 的手算值对不上。

---

## 4.7 测试讲读：四张质检证书

**① 位置 0 = 恒等（`test_rope_position_zero_is_identity`）**：所有位置编号都是 0 时，角度全 0，$\cos 0 = 1$、$\sin 0 = 0$，旋转公式退化成 $x_{\text{even}} \times 1 - x_{\text{odd}} \times 0$——输出必须和输入一模一样。位置 0 是"原点"，原点不该扭动向量。

**② 旋转保长度（`test_rope_preserves_norm`）**：`out.norm(dim=-1)` 必须等于 `x.norm(dim=-1)`（`norm` 是向量长度，沿最后一维算）。旋转只改朝向不改长度——长度里装着"语义强度"，位置编码无权篡改。这条性质同时是"拼回没拼错"的探测器：交错拼错位置，长度碰巧也不变，但配合测试③就露馅。

**③ 手算一对（`test_rope_hand_computed_pair`）**：$d_k = 2$（只有一对），位置 1，$\omega_0 = \theta^0 = 1$，转角正好 1 弧度。输入 $[1, 0]$ 转 1 弧度得 $(\cos 1, \sin 1) \approx [0.5403, 0.8415]$。这个测试把你的配对方向、旋转方向、查表逻辑全部钉死在可手算的刻度上。

**④ 相对位置（`test_rope_relative_position`）**——本章的毕业考：

```python
def score(m, n):
    q_rot = rope(q.unsqueeze(0), torch.tensor([m]))[0]
    k_rot = rope(k.unsqueeze(0), torch.tensor([n]))[0]
    return (q_rot @ k_rot).item()
assert abs(score(5, 2) - score(10, 7)) < 1e-4
assert abs(score(7, 2) - score(12, 7)) < 1e-4
```

`q.unsqueeze(0)` 给向量加一个前置维度（`(8,)` 变 `(1, 8)`，凑齐"序列维"），`[0]` 再取出来。核心是两条断言：

- $\text{score}(5, 2)$ vs $\text{score}(10, 7)$：绝对位置完全不同（5 和 2 vs 10 和 7），但**差值都是 3**——点积必须相等；
- $\text{score}(7, 2)$ vs $\text{score}(12, 7)$：差值都是 5——也必须相等。

4.2 节推导的"点积只依赖 $n - m$"从纸面公式变成了跑在 GPU 上的断言。如果你的频率公式、配对、旋转方向有任何一处不对，这两组数就对不上。

> 📌 **划重点：** 注意力分不清词序，RoPE 用"旋转向量"刻入位置：$d$ 维两两配对，第 $i$ 对按角度 $\text{pos} \cdot \theta^{-2i/d}$ 旋转——高频对管近距离、低频对管远距离（钟表原理）。cos/sin 预计算成表、注册为 buffer（不算梯度但跟着模型走）。旋转复合 = 角度相加，所以点积只依赖相对位置 $n - m$。

---

## 动手练习

1. 实现 `RotaryPositionalEmbedding` 的 `__init__` 和 `forward`，跑 `bash scripts/gpu_pytest.sh w06`——**本周 12 个测试应该全部变绿**，截图留念。
2. 纸笔题：$\theta = 10000$、$d_k = 8$，算出 4 个频率对各自的 $\omega_i$（$i = 0, 1, 2, 3$），感受一下衰减速度。（提示：$10000^{1/4} = 10$，$10000^{1/2} = 100$）
3. 思考题：测试④里 $\text{score}(5, 2)$ 和 $\text{score}(2, 5)$ 相等吗？（提示：$R_{n-m}$ 和 $R_{m-n}$ 互为转置，点积 $q^T R k$ 换成转置后是什么？）想清楚"相对位置"里**方向**有没有被保留。

## 参考答案

第 1 题实现见 `reference/attention.py` 的 `RotaryPositionalEmbedding`（卡住 20 分钟再看，看完合上书自己重写）。

第 2 题：$\omega_0 = 1$、$\omega_1 = 10000^{-1/4} = 1/10$、$\omega_2 = 10000^{-1/2} = 1/100$、$\omega_3 = 10000^{-3/4} = 1/1000$——每往后一对慢 10 倍（$d_k = 8$ 时相邻频率比是 $\theta^{2/d} = 10$）。

第 3 题：一般**不相等**。$\text{score}(m, n) = q^T R_{n-m} k$，交换后变成 $q^T R_{m-n} k = q^T R_{n-m}^T k = (R_{n-m} q) \cdot k$——相当于把"谁在左谁在右"换了位，而 q 和 k 是两个不同的向量，结果通常不同。**方向信息被保留了**：模型分得清"往前数 3 个词"和"往后数 3 个词"。这正是我们想要的——"前面的主语"和"后面的宾语"是两种不同的关系。

---

至此，Week 6 的三个零件全部到手：数值稳定的 softmax、带因果掩码的缩放点积注意力、多频率 RoPE。它们下周就会装进真机——**多头注意力**把本周的单头复制几份并行跑，再和 Week 5 的 Linear、RMSNorm、SwiGLU 拼成完整的 TransformerBlock。你的第一个 GPT，下周见。

👉 **[Week 7：组装 Transformer——你的第一个 GPT](../week07/README.md)**

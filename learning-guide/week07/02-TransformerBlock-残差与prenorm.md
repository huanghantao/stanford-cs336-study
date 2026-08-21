# 第 2 章：TransformerBlock——残差与 pre-norm

> 本章你将：
> - 搞懂**残差连接（residual connection）**凭什么被称为"梯度高速公路"——没有它，几十层的网络根本训不动；
> - 一句话分清 **pre-norm 和 post-norm**，知道为什么现代大模型全选 pre-norm；
> - 组装 `TransformerBlock`：两个 RMSNorm、一个多头注意力、一个 SwiGLU，外加两次"加回输入"；
> - 讲读本周最漂亮的测试 `test_block_residual_identity`：把输出投影清零，块就退化成**恒等映射**。

---

## 2.1 先看清要解决的问题：层叠得越深，训练越难

第 1 章的多头注意力加上 Week 5 的 SwiGLU，你已经有了"思考"的全部原料。自然的想法是：**叠**。一块不够聪明就叠两块，两块不够叠几十块——GPT-3 叠了 96 层。

但如果只是简单粗暴地"输出喂给下一层"：

$$
x \to \text{Attention}(x) \to \text{FFN}(x) \to \text{Attention}(x) \to \cdots
$$

训练时会撞上两堵墙（你在 matrix-intuition W8 训练两层网络时还没遇到，因为才两层）：

1. **梯度消失。** 回忆 Week 1 第 4 章：梯度沿计算图**反向**一路乘回去。几十层意味着几十个导数因子连乘——每个因子只要略小于 1，乘到最后梯度就小得等于零，底层的参数收不到任何"该怎么改"的信号。
2. **信号漂移。** 每一层都会改变激活值的尺度，几十层下来数值范围飘得没法看（这正是 Week 5 RMSNorm 要解决的"统一尺子"问题）。

**残差连接**用一个加法同时缓解这两堵墙：

$$
x \to x + \text{Attention}(\dots)
$$

把输入**原封不动地加回输出**。就这么简单？就这么简单，但它是深度学习史上最重要的技巧之一。

---

## 2.2 梯度高速公路：为什么"加回 x"就够了

盯着 $\text{out} = x + f(x)$ 这个式子，从反向传播的角度看它：

$$
\frac{\partial\ \text{out}}{\partial x} = 1 + \frac{\partial f}{\partial x}
$$

梯度 = **1** + 一小项。哪怕 $f$ 的导数再小（趋近 0），那个 **1** 永远立在那里——梯度可以顺着"加法"这条直通道几乎无损地穿过几十层，直达最底层。这就是"高速公路"的比喻：普通层是蜿蜒的乡道（每层都要穿过 $f$ 的导数），残差连接在旁边修了一条直达高速，梯度想走乡道走乡道、想上高速上高速。

还有一个同样重要的视角——**学习的难度**。没有残差时，第 $n$ 层必须学会"完整的映射"；有残差时，它只需要学一个**修正量** $f(x)$：输入已经白送了一份 $x$，$f$ 只需回答"在 $x$ 的基础上还要改什么"。学"恒等映射 + 微调"远比学"从零造映射"容易——事实上，如果某一层确实没用，它只要把 $f$ 学成 0 就能变成透明的恒等层，网络深度自动"可深可浅"。本章结尾的测试会把这一点变成跑在 GPU 上的断言。

> 📌 **AI 联系：** 残差连接（ResNet，2015）是让网络从"二十层封顶"跃升到"百层起步"的关键发明，如今所有大模型都是它的受益者。Llama-3-405B 有 126 层，每一层都靠这条高速公路供着梯度。

---

## 2.3 pre-norm vs post-norm：一句话之争

RMSNorm 放在哪？两种摆法：

| 结构 | 公式 | 一句话评价 |
|---|---|---|
| post-norm（原始 Transformer） | $x + \text{Norm}(f(x))$——Norm 加在残差之后 | 训练初期不稳，要精心调 warmup；但收敛后效果略好 |
| **pre-norm（现代主流）** | $x + f(\text{Norm}(x))$——Norm 加在分支内部 | 梯度高速公路全程"干净"（Norm 不在高速路上），几十层也能稳定开训 |

一句话记忆：**post-norm 把 Norm 堵在高速公路上，pre-norm 把它挪进匝道**。我们（和 Llama、Qwen 等几乎所有现代模型）选 pre-norm。于是 TransformerBlock 的完整定义是：

$$
\begin{aligned}
x &\leftarrow x + \text{Attention}(\text{RMSNorm}(x)) \\\\
x &\leftarrow x + \text{SwiGLU}(\text{RMSNorm}(x))
\end{aligned}
$$

两个子层（注意力、前馈），每个都套同一个模式：**先归一化 → 干正事 → 加回输入**。

---

## 2.4 组装：参考答案逐行讲

打开 `llmlab/transformer.py` 的 `TransformerBlock`，对照参考答案（`reference/transformer.py`）：

```python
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
```

这可能是全书"技术含量最低、历史含量最高"的十行代码——全部是你写过的零件，照着 2.3 节的公式摆好就行：

1. **构造**：`ln1` 是注意力前的 RMSNorm，`attn` 是第 1 章组装好的多头注意力（`rope` 原样透传给它），`ln2` 是 FFN 前的 RMSNorm，`ffn` 是 Week 5 的 SwiGLU。四个零件、零个新算法。
2. **forward 第一行**：`x + self.attn(self.ln1(x))`——读法从里到外：先 `ln1` 归一化，再 `attn` 做注意力，最后 `+ x` 加回原始输入。这正是 $x \leftarrow x + \text{Attention}(\text{RMSNorm}(x))$。
3. **forward 第二行**：同一个模式，把注意力换成 SwiGLU。
4. 注意两块 RMSNorm 是**两个独立对象**（`ln1` 和 `ln2` 各有各的 `weight` 向量），不能共用一个——它们学的"尺子刻度"不同。

> ⚠️ **易踩坑：** 三个高频错误，每一个都有测试等着你：
> 1. 写成 `x + self.attn(x)`（忘了 `ln1`）——pre-norm 变 no-norm；
> 2. 写成 `self.ln1(x + self.attn(x))`——摆成了 post-norm；
> 3. 写成 `self.attn(self.ln1(x))`（忘了 `+ x`）——高速公路被拆了，`test_block_residual_identity` 必然挂。
> 写完对照 2.3 节的公式逐符号核对一遍，只要十秒钟。

---

## 2.5 测试讲读：全零投影时，块 = 恒等映射

`test_block_residual_identity` 是本周最有教学味的测试，值得逐行读：

```python
def test_block_residual_identity(mod):
    tf = mod("transformer")
    torch.manual_seed(0)
    block = tf.TransformerBlock(d_model=16, num_heads=4, d_ff=32)
    # 把注意力输出投影和 FFN 输出投影清零 → 块退化为恒等映射（残差的教学点）
    with torch.no_grad():
        block.attn.o_proj.weight.zero_()
        block.ffn.w2.weight.zero_()
    x = torch.randn(2, 4, 16)
    assert torch.allclose(block(x), x, atol=1e-6)
```

它干了件"坏事"：把两个**输出投影**的权重矩阵清零——

- `block.attn.o_proj.weight.zero_()`：注意力的最后一步 $\text{out}\,W_o$ 变成 $\text{out} \times 0 = 0$。于是 $\text{Attention}(\cdot)$ 整个分支输出全零。
- `block.ffn.w2.weight.zero_()`：同理，SwiGLU 的最后一步 `w2` 输出全零，整个 FFN 分支输出全零。

两个分支都输出零之后，块的前向变成：

$$
x + 0 + 0 = x
$$

**输出必须和输入一模一样**——这就是断言 `torch.allclose(block(x), x)` 检查的事。它证明了一件深刻的工程事实：**残差结构下，块天然以恒等映射为"基准"，分支只是往上叠加修正**。把分支的贡献关掉，信息流毫发无损地穿过去。这正是 2.2 节"学恒等 + 微调比从零学映射容易"的直接证据，也是深度网络好训练的结构性原因。

两个新面孔：

- **`with torch.no_grad():`**：上下文管理器（`with` 语句），块内的所有张量运算**不记录计算图**。直接修改参数权重属于"旁门操作"，不该进入自动求导的记录，用它包起来是标准做法。
- **`.zero_()`**：把张量所有元素置零。结尾的下划线 `_` 是 PyTorch 的命名约定：**带 `_` 的方法是原地修改**（in-place，直接改自己），不带的返回新张量。

> 💡 **你可能会问：这个测试有什么实际用处，又不是真的要把权重清零？**
>
> 它是"残差真的接对了"的探针。如果你 forward 里忘了 `+ x`，清零分支后输出是 0 而不是 x，测试立刻红；如果你把 Norm 摆错位置（post-norm），分支清零后还要过一次 `ln2`，输出也不等于 x。一个测试同时看住了残差和 pre-norm 两件事。

> 📌 **划重点：** TransformerBlock = `x + Attention(RMSNorm(x))` 然后 `x + SwiGLU(RMSNorm(x))`，十行代码。残差连接给梯度修了条"恒等高速公路"（导数里永远有个 1），还把每层的学习目标从"造映射"降成"学修正"；pre-norm 把 Norm 挪进分支内部，让高速公路全程干净。清零输出投影，块就退化成恒等映射——这不是巧合，是深度网络可训练的结构根基。

---

## 动手练习

1. 实现 `llmlab/transformer.py` 里 `TransformerBlock` 的 `__init__` 和 `forward`，跑 `bash scripts/gpu_pytest.sh w07`，确认 `test_block_residual_identity` 变绿。
2. 思考题：2.5 节的测试为什么只清 `o_proj` 和 `w2`，不清 `q_proj`、`w1`、`w3`？清了它们块还能退化成恒等映射吗？
3. 纸笔题：post-norm 结构 $x \leftarrow \text{Norm}(x + f(x))$ 里，把 $f$ 的输出清零，输出是 $x$ 吗？为什么？（这就是 post-norm 没有"恒等基准"性质的原因。）

## 参考答案

第 1 题实现见 `reference/transformer.py` 的 `TransformerBlock`（卡住 20 分钟再看——但本章真的只有两行核心代码，先看公式再写）。

第 2 题：不能。`o_proj` / `w2` 是各自分支的**最后一道关**，它们为零时无论前面算出什么，分支输出都是零。而 `q_proj` 为零只会让注意力输出"某个固定向量"（v 的加权和与 q 无关），`w1`/`w3` 为零会让 SiLU(0)·w3(x) 这种中间量变形——经过后面非零的投影，分支输出不是零，块就不再是恒等映射。这个测试专门挑"看门人"下手，设计的用意就在于此。

第 3 题：不是。$f$ 清零后输出是 $\text{Norm}(x)$——Norm 还在高速公路上，它会把 x 的尺度重新洗一遍，输出 ≠ 输入。post-norm 的残差路上"设有收费站"，梯度必须经过 Norm 的导数，这就是它深层难训、而 pre-norm 受青睐的原因。

---

标准件造好了。下一章把 N 个 TransformerBlock 串起来，前后接上 Embedding 和 LM head——**你的第一个完整 GPT**。

👉 **[第 3 章：完整 LM——从 token 到 logits](./03-完整LM-从token到logits.md)**

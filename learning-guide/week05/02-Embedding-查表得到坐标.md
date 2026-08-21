# 第 2 章：Embedding——查表得到坐标

> 本章你将：
> - 接上 matrix-intuition 的"词变坐标"：嵌入（embedding）就是给每个 token 发一个向量坐标；
> - 看懂"one-hot @ W = 查表"这个恒等式，从此不怕任何 embedding 公式；
> - 学会 PyTorch 的整数张量索引魔法 `weight[ids]`；
> - 亲手实现 `Embedding`，跑绿 `test_embedding_lookup`。

---

## 2.1 动机：神经网络不吃整数

Week 4 你的分词器能把 `"Once upon a time"` 编成一串 token 编号，比如 `[12, 389, 45, 210]`。但线性层吃的是向量，不是整数——而且整数本身会"骗人"：编号 389 和 390 在数值上相邻，可这两个 token 的含义可能风马牛不相及。整数编号只是**身份证**，不携带任何语义。

matrix-intuition 的 W1D5 你玩过这个思想实验：**把每个词表示成一个坐标（向量），让意思相近的词坐标也相近**——"猫"和"狗"的坐标挨得近，"猫"和"微积分"离得远。这样，"语义"就变成了几何：点积量相似度（matrix-intuition 的老朋友），距离量亲疏。

**嵌入层（embedding layer）**就是负责这件事的零件：维护一张大表，第 t 行是 token t 的坐标。输入编号，输出坐标。

> 📌 **AI 联系：** 每个大语言模型的第一层都是 embedding。Llama 的词表 12 万、每个 token 的坐标 4096 维，这张表本身就是 5 亿个参数。训练结束后，语义相近的 token 在这张表里的坐标真的会聚在一起——"词变坐标"不是比喻，是模型对语言的压缩理解。

---

## 2.2 数学家的写法：one-hot 乘 W

先看一个"绕远路"的写法，它是理解 embedding 的钥匙。

token t 可以写成一个**one-hot 向量**：长度 = 词表大小 $V$，只有第 t 个位置是 1，其余全是 0。比如 $V = 5$、token 2 的 one-hot 是 $[0, 0, 1, 0, 0]$。

现在算一下 one-hot 向量乘嵌入矩阵 W（形状 $(V, d_{model})$，第 t 行是 token t 的坐标）：

$$
\begin{bmatrix} 0 & 0 & 1 & 0 & 0 \end{bmatrix}
\begin{bmatrix} \text{— 第 0 行 —} \\\\ \text{— 第 1 行 —} \\\\ \text{— 第 2 行 —} \\\\ \text{— 第 3 行 —} \\\\ \text{— 第 4 行 —} \end{bmatrix}
= \text{— 第 2 行 —}
$$

用第 1 章的"配方"读法：输出是每个输入分量乘上 W 对应行再加总——0 乘谁都消失，只有那个 1 把**第 2 行原样捞了出来**。

$$
\text{one-hot}(t) \cdot W = W \text{ 的第 } t \text{ 行}
$$

**one-hot 乘矩阵 = 查表。** 这就是 embedding 的全部数学。实际代码当然不会去造那个巨长的 one-hot 向量再乘（浪费 99.99% 的计算）——知道"它在数学上等于查表"之后，直接按下标取行就行。数学给你理解，工程给你捷径。

> 💡 **你可能会问：embedding 的坐标是一开始就带语义的吗？**
>
> 不是。初始时整张表是随机数（见 2.4 节），语义是**训练出来的**：预测下一个词时，"猫"和"狗"常出现在相似语境，梯度会把它们的坐标推向相似的方向（Week 1 的三步曲 + Week 8 的交叉熵在背后发力）。你现在造的只是"表"，Week 9 训练完回头看，表里已经长出了意义。

---

## 2.3 PyTorch 的索引魔法：`weight[ids]`

Python 列表你写过 `a[3]`（取第 3 个元素）。PyTorch 把这个语法推广到了**整数张量**：用一个整数张量当下标，结果是"把对应行全部取出来，按下标的形状摆好"。

```python
import torch

w = torch.arange(40, dtype=torch.float32).reshape(10, 4)  # 10 行 4 列的表：第 t 行是 [4t, 4t+1, 4t+2, 4t+3]
ids = torch.tensor([[1, 3], [7, 0]])                       # 形状 (2, 2) 的一批编号
out = w[ids]
print(out.shape)    # torch.Size([2, 2, 4]) —— 下标什么形状，输出就在后面接一维 4
print(out[0, 0])    # tensor([4., 5., 6., 7.]) —— 第 1 行
print(out[1, 1])    # tensor([0., 1., 2., 3.]) —— 第 0 行
```

读法一句话：**下标张量的每个整数 i，都原地"膨胀"成表的第 i 行**。`(2, 2)` 的编号张量进去，`(2, 2, 4)` 的坐标张量出来——每个编号都换上了它的 4 维坐标。

（`torch.arange(40)` 造出 `[0, 1, ..., 39]`，`.reshape(10, 4)` 把它重新排成 10 行 4 列——reshape 是"数据不动，只改变看它的形状"。这正是测试 `test_embedding_lookup` 里造表的方法。）

> ⚠️ **易踩坑：** 用来索引的 `ids` 必须是**整数**张量（`torch.long`，Week 1 说过 long 就是 int64）。分词器输出的编号天然是整数，没问题；但如果你手动造 `torch.tensor([[1.0, 3.0]])`（float），会报 `IndexError: tensors used as indices must be long, int, byte or bool tensors`。

---

## 2.4 写代码：`Embedding` 类

参考答案（`reference/modules.py`）：

```python
class Embedding(nn.Module):
    """嵌入层：给每个 token id 查一行向量（查表 = one-hot @ W 的快捷方式）。

    权重形状 (vocab_size, d_model)：第 t 行就是 token t 的"坐标"。
    初始化：标准正态截断到 ±3σ。
    """

    def __init__(self, num_embeddings: int, embedding_dim: int):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.weight = nn.Parameter(torch.empty(num_embeddings, embedding_dim))
        _trunc_normal_(self.weight, std=1.0)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.weight[token_ids]
```

和 `Linear` 对照着看，骨架几乎一样，只有三处不同：

1. **表的大小**：`num_embeddings` 是词表大小 $V$（你的分词器认识多少个 token），`embedding_dim` 是坐标的维度 $d_{model}$。权重形状 $(V, d_{model})$，**第 t 行 = token t 的坐标**。
2. **初始化标准差**：`std=1.0` 的标准正态（截断到 $\pm 3\sigma$），不像 Linear 那样按维度缩放——这张表是"被查的"，不参与矩阵乘法的累加，不需要那个缩放。
3. **forward 一行**：`self.weight[token_ids]`，就是 2.3 节的索引魔法。任意形状的整数编号张量进来，"原形状 + 最后一维 $d_{model}$"的坐标张量出去。

参数名也有讲究：`num_embeddings` / `embedding_dim` 和 PyTorch 官方 `nn.Embedding` 的参数名一致——你的实现和官方版**完全同构**，以后读任何开源代码都脸熟。

实现完跑：

```bash
make sync
bash scripts/gpu_pytest.sh w05
```

`test_embedding_lookup` 变绿：它把 weight 改成"第 t 行 = [4t, 4t+1, 4t+2, 4t+3]"，再查 `[[1, 3], [7, 0]]`，检查你取回来的行对不对、形状是不是 `(2, 2, 4)`。

> 📌 **划重点：** Embedding = 一张 $(V, d_{model})$ 的坐标表，第 t 行是 token t 的向量。数学上等于 one-hot 向量乘 W，工程上就是一行 `weight[token_ids]`——知道等价关系，走工程捷径。

---

## 动手练习

1. 实现 `llmlab/modules.py` 里的 `Embedding`，sync 后跑 `bash scripts/gpu_pytest.sh w05`，确认 `test_embedding_lookup` 绿。
2. 纸笔题：词表大小 $V = 50000$、$d_{model} = 768$ 的 Embedding 有多少个参数？（Week 7 第 4 章要数整个模型的参数，先练练手。）
3. 思考题：一个 `(32, 128)` 的 token 编号张量（32 段文本、每段 128 个 token）经过 `Embedding(50000, 768)`，输出形状是什么？参数量变了吗？
4. 挑战题：如果两个 token 的编号各出现一次但位置不同（`[5, 9]` 和 `[9, 5]`），它们的 embedding 结果是什么关系？这告诉你 embedding 知不知道"顺序"？

## 参考答案

第 1 题实现见 `reference/modules.py` 的 `Embedding` 类（卡住 20 分钟再看）。

第 2 题：$50000 \times 768 = 38{,}400{,}000$，约 3840 万个参数。

第 3 题：输出形状 `(32, 128, 768)`——每个编号原地膨胀成 768 维坐标。参数量不变：查表不新增参数，表还是那张表。

第 4 题：`[5, 9]` 和 `[9, 5]` 的 embedding 是同样两行向量、顺序对调。表里没有"位置"信息——**embedding 不知道顺序**，token 放哪一行坐标都一样。顺序要靠 Week 6 的 RoPE 位置编码补回来，这是 Transformer 设计里最关键的分工之一。

---

> 零件去向预告：Embedding 在下周（W6）休息，到下下周（W7）组装时它是完整 LM 的**第一层**（token 进，坐标出）；而它的权重转置一下，还会复用在**最后一层** lm head 上（坐标进，词表打分出）。

现在 token 变成了坐标向量。但这些向量在网络里层层传递时，数值会越传越飘——下一章造那把"统一的尺子"：**RMSNorm**。

👉 **[第 3 章：RMSNorm——统一尺子](./03-RMSNorm-统一尺子.md)**

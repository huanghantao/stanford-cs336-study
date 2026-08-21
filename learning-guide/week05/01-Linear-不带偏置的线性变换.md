# 第 1 章：Linear——不带偏置的线性变换

> 本章你将：
> - 看懂 `y = xWᵀ` 的本质：这就是 matrix-intuition W3 的"矩阵 = 变换"，神经网络里最忙的一块砖；
> - 学会权重形状 `(d_out, d_in)` 的读法：**第 i 行 = 第 i 个输出特征的配方**；
> - 说清现代 LLM 为什么不要 bias（偏置）；
> - 理解截断正态初始化 std = $\sqrt{2/(d_{in}+d_{out})}$ 的动机；
> - 亲手实现 `Linear`，跑绿前两个测试。

---

## 1.1 动机：网络里每一块砖都是"变换"

Week 2 你用 `nn.Linear` 拼过两层网络，当时我们只管"它能把向量变个形状"。现在是时候把它拆开，亲手造一遍了——因为接下来三周，你见到的**每一个**部件（Embedding 的输出投影、注意力的四个投影、SwiGLU 的三个矩阵、最后的 lm head）全是它。

回忆 matrix-intuition Week 3 的心法：**矩阵 = 变换**。一个向量 x 乘上矩阵 W，就是被"旋转、拉伸、压缩"到另一个空间。线性层干的就是这件事：

$$
y = x W^T
$$

- x 是输入向量，长度 $d_{in}$（比如一个 token 的 512 维表示）；
- W 是权重矩阵，形状 $(d_{out}, d_{in})$；
- y 是输出向量，长度 $d_{out}$。

右上角的小 T 是**转置（transpose）**：行列互换。为什么要转置？马上讲形状你就明白了。

> 📌 **AI 联系：** 一个 7B 模型里，绝大多数参数都躺在几十个 Linear 层的权重矩阵里。训练大模型，说穿了就是在调这几百个矩阵里的几十亿个数。你现在造的是整栋楼用量最大的那块砖。

---

## 1.2 读矩阵的新姿势：第 i 行 = 第 i 个输出特征的"配方"

慢着，先别急着写代码。`W` 的形状为什么是 $(d_{out}, d_{in})$ 而不是反过来？这里藏着读一切权重矩阵的心法。

把 $y = xW^T$ 展开一个输出分量看看。$y$ 的第 1 个分量，是 x 和 $W^T$ 的第 1 列做点积；而 $W^T$ 的第 1 列就是 W 的第 1 **行**。所以：

$$
y_i = x \cdot W_{\text{第 } i \text{ 行}} = \sum_{j=1}^{d_{in}} x_j \, W_{ij}
$$

用人话读：**输出的第 i 个特征，是把输入的各个分量按"W 的第 i 行"这个配方加权混合出来的。** 第 i 行的每个数回答："输入的第 j 个分量，对输出的第 i 个特征贡献多大（正贡献还是负贡献）？"

一个手算例子（就是测试里的那个）。$d_{in} = 3$、$d_{out} = 2$：

$$
W = \begin{bmatrix} 1 & 0 & -1 \\\\ 0 & 2 & 1 \end{bmatrix}, \qquad x = \begin{bmatrix} 1 & 2 & 3 \end{bmatrix}
$$

- 输出第 1 个特征：用第 1 行配方 $[1, 0, -1]$：$1 \times 1 + 2 \times 0 + 3 \times (-1) = -2$——读作"看第 1 个输入分量，扣掉第 3 个"；
- 输出第 2 个特征：用第 2 行配方 $[0, 2, 1]$：$1 \times 0 + 2 \times 2 + 3 \times 1 = 7$——读作"加倍看第 2 个分量，加上第 3 个"。

所以 $y = [-2, 7]$。**行 = 配方，有几行就有几个输出特征**——这就是 W 把 $d_{out}$ 放在第一维的原因。

> 💡 **你可能会问：那 `xWᵀ` 里的转置到底图什么？**
>
> 纯粹是为了让"配方按行摆放"和矩阵乘法的形状规则兼容。矩阵乘法要求"左边的列数 = 右边的行数"：x 是 $(\ldots, d_{in})$，W 是 $(d_{out}, d_{in})$，直接乘对不上；把 W 转置成 $(d_{in}, d_{out})$，中间的 $d_{in}$ 刚好被点积吃掉，结果是 $(\ldots, d_{out})$。等价写法 $y = Wx$（把 x 当列向量）在数学书上更常见，但 PyTorch 里张量的特征都在**最后一维**，所以工程上统一写成 `x @ W.T`。

---

## 1.3 为什么不要 bias？

教科书里的线性层是 $y = xW^T + b$，多一个偏置向量 b（每个输出特征加一个常数）。我们的 `Linear` **没有 b**——这不是偷懒，是现代 LLM 的惯例：Llama、PaLM 等主流模型的线性层全部不带 bias。原因一句话：**去掉 bias 几乎不损失表达能力（后面的归一化层会补上"平移"的作用），还能让计算更简洁、训练更稳**，于是业界干脆统一不加。

---

## 1.4 初始化：一开始的 W 填什么？

W 是参数，训练前总得有个初始值。全填 0 行不行？不行——那样每个输出特征的配方一模一样，梯度也一模一样，训练时所有行会"齐步走"，永远分不出差异（这叫对称性问题，直觉一句话：一排一模一样的士兵，教官没法因材施教）。

所以初始值要**随机**，但随机的"幅度"有讲究。我们用的是**截断正态分布（truncated normal）**：

$$
\text{std} = \sqrt{\frac{2}{d_{in} + d_{out}}}
$$

"正态分布"就是那条钟形曲线：大多数值挤在均值（0）附近，越远的越稀少；"截断"是把超出 $\pm 3$ 倍标准差的值扔掉重采，防止个别离谱的初始值。

为什么标准差取 $\sqrt{2/(d_{in}+d_{out})}$？直觉版一句话：**输出是 $d_{in}$ 个数加权求和，权重越大、维度越高，输出的数值就越大**——尺度会随维度膨胀。把标准差按"维度之和的平方根"往下压，就能让输出尺度和输入大致持平，不管这层是 8 维还是 8192 维。数值不飘，训练才稳（这个"飘"字，第 3 章 RMSNorm 还会回来收拾它）。

> ⚠️ **易踩坑：** 初始化的标准差和输入维度挂钩，所以 `Linear(512, 1024)` 和 `Linear(1024, 512)` 的初始权重分布不一样。测试 `test_linear_no_bias_and_init` 会真的去量你权重的标准差（要求接近 $\sqrt{2/(512+1024)}$）和最大值（不许超过 3 倍标准差），随手用 `torch.randn` 是过不了关的。

---

## 1.5 写代码：`Linear` 类

先看参考答案的全貌（`reference/modules.py`），再逐段讲：

```python
class Linear(nn.Module):
    """线性层 y = xWᵀ（不接 bias）。

    权重 W 的形状是 (d_out, d_in)：第 i 行是"第 i 个输出特征"的配方。
    初始化：均值 0、标准差 sqrt(2/(d_in+d_out)) 的截断正态（±3σ）。
    """

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        std = math.sqrt(2.0 / (in_features + out_features))
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        _trunc_normal_(self.weight, std=std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x 的最后一维是 d_in，其余维随便（batch、seq……）
        return x @ self.weight.T
```

逐个零件讲：

1. **`class Linear(nn.Module)`**：Week 2 说过，`nn.Module` 是 PyTorch 里"神经网络零件"的基类——继承它，你的类就自动获得"登记参数、搬到 GPU、保存存档"等能力。
2. **`super().__init__()`**：调用父类 `nn.Module` 的构造函数，完成"零件注册处"的初始化。**每次自定义 Module 都必须写**，忘了它，后面登记参数时会报 `AttributeError: cannot assign parameters before Module.__init__() call`。
3. **`self.in_features = in_features`**：把构造参数存成属性，方便以后查（测试不查，但这是好习惯）。
4. **`std = math.sqrt(2.0 / (in_features + out_features))`**：1.4 节的公式。`math` 是 Python 标准库的数学模块（文件顶部已 `import math`）。
5. **`self.weight = nn.Parameter(torch.empty(out_features, in_features))`**——两个新面孔一起讲：
   - `torch.empty(行, 列)`：造一个指定形状、**内容未初始化**的张量（内存里有什么算什么，纯属占坑，马上会被初始化覆盖）。
   - `nn.Parameter(...)`：把张量**登记为可学习参数**。Week 1 的 `requires_grad_(True)` 是给单个张量挂追踪器；`nn.Parameter` 是"挂追踪器 + 告诉 Module 这是我的旋钮"二合一——优化器（Week 2 的管家）就是通过它找到所有要调的参数。
6. **`_trunc_normal_(self.weight, std=std)`**：战场文件里**已给定**的辅助函数，不用你写。它把 weight 就地填成截断正态（函数名末尾的下划线还是 Week 1 那个约定：就地修改）。
7. **`forward`**：Week 2 讲过，调用 `lin(x)` 时 PyTorch 实际执行的是 `lin.forward(x)`。这里就一行：
   - `self.weight.T`：`.T` 是转置的简写属性（行列互换），把 $(d_{out}, d_{in})$ 变成 $(d_{in}, d_{out})$；
   - `x @ self.weight.T`：`@` 是矩阵乘法运算符（Week 1 第 2 章）。注意注释里那句话：**x 只要是"最后一维 = $d_{in}$"就行**，前面可以带任意多个维——`(d_in,)` 的单向量、`(batch, d_in)` 的一批向量、将来 `(batch, seq_len, d_in)` 的一整段文本，全都通吃。`@` 会自动只对最后两维做矩阵乘。

现在轮到你了：打开 `llmlab/modules.py`，把 `Linear` 的 `__init__` 和 `forward` 里的 `raise NotImplementedError(...)` 换成实现，然后：

```bash
make sync
bash scripts/gpu_pytest.sh w05
```

预期：7 个红里，`test_linear_forward` 和 `test_linear_no_bias_and_init` 变绿。

> 📌 **划重点：** 线性层 = 矩阵变换 $y = xW^T$。权重形状 $(d_{out}, d_{in})$，**第 i 行 = 第 i 个输出特征的配方**。现代 LLM 惯例不要 bias；初始化用截断正态，std = $\sqrt{2/(d_{in}+d_{out})}$，让输出尺度不随维度膨胀。

---

## 动手练习

1. 实现 `llmlab/modules.py` 里的 `Linear`（`__init__` 和 `forward`），sync 后跑 `bash scripts/gpu_pytest.sh w05`，确认 `test_linear_forward`、`test_linear_no_bias_and_init` 两个测试绿。
2. 纸笔题：`Linear(4, 2)` 的权重 W 形状是什么？如果 W 的第 2 行是 $[0, 1, 0, -1]$，输入 $x = [5, 3, 9, 2]$，输出的第 2 个特征是多少？这个特征"在听"输入的哪几个分量？
3. 思考题：`x @ self.weight.T` 写成 `self.weight @ x` 行不行？（提示：想想测试里 x 的形状 `(2, 3)`——两个样本一批进来。）

## 参考答案

第 1 题实现见 `reference/modules.py` 的 `Linear` 类（卡住 20 分钟再看，看完合上书自己重写）。

第 2 题：W 形状 $(2, 4)$；输出第 2 个特征 $= 5 \times 0 + 3 \times 1 + 9 \times 0 + 2 \times (-1) = 1$；它只听第 2 和第 4 个分量（第 1、3 个被配方里的 0 屏蔽了）。

第 3 题：不行。`self.weight @ x` 要求 x 的**行数**等于 $d_{in}$，也就是"特征在行的方向"；而工程上 x 的形状是 $(\ldots, d_{in})$，特征在最后一维。对 `(2, 3)` 的 x，`weight @ x` 直接形状不匹配报错。

---

> 零件去向预告：Linear 是用量最大的砖。下周（W6）的注意力机制里，Q/K/V/O 四个投影矩阵全是 Linear；下下周（W7）组装时，每个 TransformerBlock 里有 6 个 Linear，最后的 lm head 也是它。

Linear 这块砖烧好了。下一章用它旁边的另一块砖解决"整数变向量"的问题：**Embedding——给每个 token 查一行坐标**。

👉 **[第 2 章：Embedding——查表得到坐标](./02-Embedding-查表得到坐标.md)**

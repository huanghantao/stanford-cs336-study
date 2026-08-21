# 第 1 章：从 numpy 到 nn.Module——重写两层网络

> 本章你将：
> - 把 matrix-intuition W8 的 numpy 两层网络"翻译"成 PyTorch，代码量反而更少；
> - 看懂 `nn.Module` 是什么：**一个会帮你记账的参数容器**；
> - 认识 `nn.Linear`：一个替你存好 $W$ 和 $b$ 的"线性变换零件"；
> - 写下本周第一个函数 `mse_loss`，顺便把 Python 类（class）的语法补齐。

---

## 1.1 先回忆：你在 numpy 里写过什么

在 matrix-intuition Week 8，你手写过一个两层网络训练 XOR。回忆一下它的样子（不用翻书，大意如下）：

```python
# matrix-intuition W8 的 numpy 版（示意，不是本周要写的代码）
params = {"W1": ..., "b1": ..., "W2": ..., "b2": ...}   # 一个字典装所有参数

def forward(X, params):
    H = relu(X @ params["W1"] + params["b1"])
    return H @ params["W2"] + params["b2"]
```

它有三个"手动挡"的麻烦：

1. **参数得自己管**：一个字典，键名靠约定，打错一个字母（`"Wl"` 和 `"W1"`）就是灵异 bug。
2. **梯度得自己算**：反向传播的每一条公式都是你手推的，改一层结构就要重推一遍。
3. **更新得自己写**：`sgd_step` 里挨个参数做 `params[k] -= lr * grads[k]`。

本周的 PyTorch 版把这三件事全部外包出去：参数交给 `nn.Module` 管、梯度交给 `backward()` 算（Week 1 第 4 章的三步曲）、更新交给优化器做（下一章）。你要写的只剩**结构**（几层、多宽）和**前向**（数据怎么流）。

> 📌 **划重点：** 从 numpy 到 PyTorch 的本质变化：你只描述"算什么"，"怎么求导、怎么更新"全部自动。

---

## 1.2 目标网络：d_in → d_hidden →(ReLU)→ d_out

本周要写的类和 numpy 版结构完全一样——**两层全连接网络**：

$$
x \;\xrightarrow{\ \text{fc1}\ }\; \underbrace{\text{ReLU}(x W_1^T + b_1)}_{\text{隐藏层}} \;\xrightarrow{\ \text{fc2}\ }\; \underbrace{h W_2^T + b_2}_{\text{输出}}
$$

三个尺寸由你定：`d_in`（输入维度，XOR 是 2）、`d_hidden`（隐藏层宽度，本周用 8）、`d_out`（输出维度，XOR 是 1）。中间的 **ReLU**（Rectified Linear Unit，整流线性单元）就是 $\text{relu}(z) = \max(0, z)$：负数归零、正数原样通过。没有它，两层线性叠起来还是一次线性变换（matrix-intuition 里你推过：线性复合线性 = 线性），XOR 这种"弯着分"的问题就永远学不会。

> 💡 **你可能会问：为什么 XOR 需要"弯着分"？**
>
> XOR 的四个点：(0,0) 和 (1,1) 是一类，(0,1) 和 (1,0) 是另一类——你画不出**一条直线**把它们分开（这叫"线性不可分"）。但加一个带 ReLU 的隐藏层，网络就能拐弯。第 4 章的决策边界图会给你看"拐出来的弯"长什么样。

---

## 1.3 上场：`TwoLayerNet` 逐行讲

打开参考答案 `reference/first_net.py`，本周的主角一共十几行：

```python
from torch import nn

class TwoLayerNet(nn.Module):
    """两层全连接网络：d_in → d_hidden →(ReLU)→ d_out。"""

    def __init__(self, d_in: int, d_hidden: int, d_out: int):
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_hidden)
        self.fc2 = nn.Linear(d_hidden, d_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.relu(self.fc1(x)))
```

你的 Python 比较生疏，我们把每个新面孔都拆开。

**第 1 个新面孔：`class TwoLayerNet(nn.Module)`——类与继承。**
`class` 是 Python 里"定义一种新类型"的关键字。括号里的 `nn.Module` 表示**继承（inheritance）**：TwoLayerNet 是 nn.Module 的一种，自动获得 nn.Module 的全部本事（管参数、搬到 GPU、存盘……），你只需要往上加自己的东西。类比：nn.Module 是"毛坯房"，自带水电（参数管理）；你的类是"装修方案"，只描述放哪几件家具（两个 Linear 层）。

**第 2 个新面孔：`def __init__(self, ...)`——构造函数。**
名字带双下划线的 `__init__` 是 Python 的约定：**当你写 `TwoLayerNet(2, 8, 1)` 造一个实例时，Python 自动调用它**。参数 `self` 指"正在被造出来的这个实例自己"——`self.fc1 = ...` 就是"给这个实例挂一个叫 fc1 的零件"。调用时不用管 self，Python 自动填。

**第 3 个新面孔：`super().__init__()`——给毛坯房通水电。**
`super()` 指"我继承的那个父类"（这里是 nn.Module）。这行 = "先把 nn.Module 自己的初始化跑一遍"——它要在内部准备好"参数登记表"等基础设施。**忘了这行，后面 `net.parameters()` 会直接报错**，这是本周易踩坑第一名，所以 llmlab 的提示里特意写了"别忘了 super().__init__()！"。

**第 4 个新面孔：`nn.Linear(d_in, d_hidden)`——一个封装好的线性变换。**
`nn.Linear(d_in, d_out)` 是一个现成的"零件"，内部存着两个参数：

- `weight`：形状 `(d_out, d_in)` 的权重矩阵；
- `bias`：形状 `(d_out,)` 的偏置向量。

调用 `self.fc1(x)` 时，它算的是 $x W^T + b$（数学上等价于 numpy 版的 `X @ W1 + b1`，见下面的易踩坑）。创建时权重自动随机初始化——这就是为什么后面训练前要"定种子"（第 4 章讲）。

**第 5 个新面孔：`forward`——只写前向，不问反向。**
`forward(self, x)` 描述数据怎么流：x 进 fc1 → ReLU → 进 fc2 → 出来。注意你**从不直接调用** `net.forward(x)`，而是写 `net(x)`——像调用函数一样调用这个实例。这是 nn.Module 的魔法：`net(x)` 时 Python 会走它的 `__call__` 机制，内部帮你做好"记录参数、挂追踪器"等杂事，再转交给你写的 `forward`。

> ⚠️ **易踩坑 ①：永远写 `net(x)`，不要写 `net.forward(x)`。** 后者绕过了 nn.Module 的记账机制，钩子（hook）等功能会失效，是坏习惯。

> ⚠️ **易踩坑 ②：nn.Linear 的权重是"横着存"的。** numpy 版你存的是 $W_1$（形状 `(d_in, d_hidden)`），前向写 `X @ W1`；PyTorch 存的是 $W_1^T$（形状 `(d_hidden, d_in)`），前向写 $xW_1^T$。两者数学结果一模一样，只是存储习惯不同——Week 5 你自己实现 Linear 时会再细聊这个"(d_out, d_in) 行=配方"的读法。

---

## 1.4 nn.Module 到底帮你管了什么

一句话：**nn.Module 是参数的容器**——挂在 `self.` 上的每个 nn.Linear（以及它们的 weight、bias），都被自动登记进一本"花名册"。登记了有什么用？

```python
net = TwoLayerNet(2, 8, 1)
for name, p in net.named_parameters():
    print(name, tuple(p.shape))
```

输出（顺序可能略有不同）：

```text
fc1.weight (8, 2)
fc1.bias   (8,)
fc2.weight (1, 8)
fc2.bias   (1,)
```

四大用途，本周就会用到前两个：

1. **要梯度**：这些参数天生挂好追踪器（`requires_grad=True`），`backward()` 时梯度自动流进它们的 `.grad`；
2. **要更新**：`net.parameters()` 把花名册交给优化器（下一章的主角），一句 `optimizer.step()` 全部更新；
3. **要搬家**：`net.to("cuda")` 一键把所有参数搬上 GPU（Week 1 第 5 章的 to_device 的类版）；
4. **要数数**：测试 `test_net_shapes` 就用它检查你的参数总数对不对：

```python
def test_net_shapes(mod):
    fn = mod("first_net")
    net = fn.TwoLayerNet(2, 8, 1)
    X = torch.randn(5, 2)
    out = net(X)
    assert out.shape == (5, 1)                    # ① 5 个样本进，5 个预测出
    n_params = sum(p.numel() for p in net.parameters())
    assert n_params == (2 * 8 + 8) + (8 * 1 + 1)  # ② 参数总数 = 25
```

两个新函数：`torch.randn(5, 2)` 造一个 5 行 2 列的**随机**张量（正态分布，当假数据用）；`p.numel()` 是 "number of elements"，数张量里有多少个数。手算验证 ②：fc1 的 weight 是 $8 \times 2 = 16$ 个、bias 8 个；fc2 的 weight $1 \times 8 = 8$ 个、bias 1 个，合计 $16 + 8 + 8 + 1 = 25$。对比一下：numpy 版你要自己维护这个字典，现在一句 `net.parameters()` 全齐。

> 📌 **AI 联系：** GPT-3 有 1750 亿个参数，但代码里你找不到任何一个"手动管理参数"的地方——全是 `nn.Module` 套 `nn.Module`，像乐高一样层层嵌套。你 Week 7 要写的 TransformerLM 也是这个套路：一个 Module 里装着几十个 Module，`.parameters()` 一口气全收上来。学会 TwoLayerNet，就学会了 GPT 的"组织形式"。

---

## 1.5 本周第一个函数：`mse_loss`

网络有了，还需要一把"尺子"量它预测得多差——**均方误差（Mean Squared Error，MSE）**：预测和目标的差，平方，再平均：

$$
\text{MSE}(\text{pred}, \text{target}) = \frac{1}{N}\sum_{i=1}^{N} (\text{pred}_i - \text{target}_i)^2
$$

为什么要平方？两个理由：差有正有负，直接平均会正负抵消（高估和低估各一半，平均误差却是 0，荒唐）；平方后大误差被放大得更狠，逼着网络优先消灭大错。

实现只有一行（参考答案）：

```python
def mse_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """均方误差：所有元素 (预测-目标)² 的平均。"""
    return ((pred - target) ** 2).mean()
```

逐个零件：`pred - target` 逐元素相减；`** 2` 是 Python 的幂运算符，逐元素平方；`.mean()` 不带参数 = 所有元素求平均，压成一个标量。注意它和 Week 1 的 `sum_of_squares` 是亲戚——除以 $N$ 而已，这个 $N$ 在求梯度时会变成每个梯度的 $2/N$ 因子，自动求导帮你算，不用管。

测试就是一次手算对拍：

```python
def test_mse_loss(mod):
    fn = mod("first_net")
    pred = torch.tensor([[1.0], [2.0], [3.0]])
    target = torch.tensor([[1.0], [2.0], [5.0]])
    # (0 + 0 + 4) / 3
    assert torch.allclose(fn.mse_loss(pred, target), torch.tensor(4.0 / 3.0))
```

手算：三个差是 $0, 0, -2$，平方是 $0, 0, 4$，平均 $4/3 \approx 1.333$。`torch.allclose(a, b)` = "a 和 b 所有元素近似相等"（浮点数比精确相等宽容一点）。

> 💡 **你可能会问：均方误差听起来不像"大模型"会用的东西？**
>
> 直觉对了一半。回归问题（预测连续数值）常用 MSE；语言模型预测的是"下一个 token 是谁"这种选择题，用的是**交叉熵**——Week 8 第 1 章专门现讲。但"损失 = 一个标量，衡量预测有多差"这个角色完全一样，本周用 MSE 把训练循环练熟，Week 8 换把尺子就行。

> 📌 **划重点：** `nn.Module` = 参数容器（挂在 self 上的层自动登记）；`nn.Linear` = 封装好的 $xW^T + b$；`forward` 只写前向，反向交给 `backward()`；`super().__init__()` 千万别忘；MSE = 差的平方的平均。

---

## 动手练习

1. 实现 `llmlab/first_net.py` 的 `mse_loss` 和 `TwoLayerNet`（`__init__` 两行 + `forward` 一行），sync 后跑 `bash scripts/gpu_pytest.sh w02`，确认 `test_mse_loss` 和 `test_net_shapes` 两个测试变绿（其余还红，是第 3、4 章的课表）。
2. 思考题（纸笔）：如果把 `TwoLayerNet(2, 8, 1)` 换成 `TwoLayerNet(2, 64, 1)`，参数总数变成多少？隐藏层宽 8 倍，参数量也是 8 倍吗？
3. 思考题：有人把 `forward` 写成 `return torch.relu(self.fc2(self.fc1(x)))`（ReLU 挪到了第二层后面）。结构和参考答案还一样吗？这样对 XOR 问题合适吗？（提示：标签是 0/1，输出最好不限正负。）

## 参考答案

第 1 题实现见 `reference/first_net.py` 的 `mse_loss` 和 `TwoLayerNet`（卡住 20 分钟再看，看完合上书自己重写）。

第 2 题：fc1：$64 \times 2 + 64 = 192$；fc2：$1 \times 64 + 1 = 65$；合计 257。参数量约 10 倍，不是 8 倍——因为 fc2 的权重也跟着隐藏层变宽了。

第 3 题：不一样了。参考答案的最后一层是纯线性输出 $hW_2^T + b_2$，可以输出任意实数，MSE 把它往 0/1 上拉；如果最后套 ReLU，输出永远 $\geq 0$，负数方向的信息被砍掉，而且当输出卡在 0 时 ReLU 的梯度是 0，参数可能"冻住"不再更新。激活函数放在**层与层之间**，最后一层裸奔，这是分类/回归网络的常见写法。

---

网络搭好了、尺子也有了。下一章回答"谁来拧旋钮"：认识优化器这位替你顺梯度调参的管家。

👉 **[第 2 章：损失函数与优化器](./02-损失函数与优化器.md)**

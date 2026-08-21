# 第 2 章：张量是什么——从 numpy 到 torch

> 本章你将：
> - 一句话说清张量（tensor）是什么：会自己算梯度的 numpy 数组；
> - 认识张量的三张"身份证"：dtype（存的什么数）、shape（几行几列）、device（住在哪）；
> - 写下本周前三个函数：`make_tensor` / `add` / `matmul`；
> - 把 matrix-intuition 的"矩阵 = 变换"直觉接到 torch 上。

---

## 2.1 张量 = 会求导的 numpy 数组

你在 matrix-intuition 里天天玩 numpy：一维数组是向量，二维数组是矩阵，乘法用 `@`。PyTorch 的**张量（tensor）**和 numpy 数组几乎是双胞胎：

| | numpy 数组 | torch 张量 |
|---|---|---|
| 存什么 | 一堆排成阵列的数 | 一堆排成阵列的数 |
| 维度叫法 | 0 维标量、1 维向量、2 维矩阵、N 维数组 | 完全一样 |
| 加减乘除、`@`、切片 | 会 | 语法几乎一样 |
| **住在 GPU 上？** | 不能 | **能** |
| **会自己算梯度？** | 不会 | **会**（第 4 章的主角） |

所以学 tensor 的正确姿势是：**先把它当 numpy 数组用**（本章和第 3 章），再解锁它多出来的两个超能力（GPU 在第 5 章，自动求导在第 4 章）。

> 📌 **AI 联系：** 大语言模型就是一台巨大的张量加工流水线。一篇文章进去变成"token 编号张量"，查表变成"向量张量"，经过几十层矩阵乘法，出来"下一个词的概率张量"。你 Week 7 组装的 GPT，每一层的输入输出都是本章这个东西。

---

## 2.2 造出第一个张量：`make_tensor`

打开战场文件 `llmlab/torch_basics.py`，第一个函数：

```python
def make_tensor(data: list) -> torch.Tensor:
    """把嵌套 list 变成 float32 张量。

    提示：torch.tensor(...) ，记得指定 dtype。
    """
    raise NotImplementedError("TODO: Week 1 —— 造张量")
```

先读懂这两行"声明"（函数的第一行）：

- `data: list` —— 参数叫 data，类型标注是 `list`（Python 列表）。类型标注只是给人看的提示，Python 不强制。
- `-> torch.Tensor` —— 返回值应该是一个 torch 张量。
- `raise NotImplementedError(...)` —— 目前的函数体：一被调用就"举手投降"。你的工作就是把这行换成真正的实现。

参考答案只有一行（`reference/torch_basics.py`）：

```python
def make_tensor(data: list) -> torch.Tensor:
    """把嵌套 list 变成 float32 张量。"""
    return torch.tensor(data, dtype=torch.float32)
```

逐个零件讲：

1. **`torch.tensor(...)`**：torch 里"从 Python 列表造张量"的工厂函数。`[[1, 2], [3, 4]]` 这种嵌套列表进去，2 行 2 列的张量出来。
2. **`dtype=torch.float32`**：指定张量里每个数用 **float32** 存（32 位浮点数，就是"带小数的数，精度约 7 位"）。

为什么要指定 dtype？因为 torch 会"看图猜谜"：你给它整数列表，它默认造成 **int64**（64 位整数）张量。而神经网络里的数几乎全是 float32——测试第一句就是 `assert t.dtype == torch.float32`，不指定就挂。

> 💡 **你可能会问：dtype 都有哪几种，怎么记？**
>
> 本周只需要记住三种：`torch.float32`（神经网络的主力，小数）、`torch.float64`（双精度小数，测试偶尔用）、`torch.long`（就是 int64 的别名，整数，将来存 token 编号用）、`torch.bool`（True/False，第 5 章的掩码用）。精度、位数的讲究 Week 10 混合精度训练再细聊。

---

## 2.3 张量的三张身份证：dtype、shape、device

任何一个张量，你都要养成条件反射，先问它三件事：

```python
import torch

t = torch.tensor([[1, 2], [3, 4]], dtype=torch.float32)
print(t.dtype)    # torch.float32 —— 存的什么数
print(t.shape)    # torch.Size([2, 2]) —— 几行几列
print(t.device)   # cpu —— 住在哪
```

| 身份证 | 回答 | 为什么重要 |
|---|---|---|
| `dtype` | 每个元素是什么数（float32？整数？布尔？） | dtype 不匹配是报错榜第一名（第 5 章速查表见） |
| `shape` | 每个维度有多长，`(2, 2)` 就是 2 行 2 列 | 矩阵乘法、广播全围着 shape 转 |
| `device` | 数据住在 `cpu` 还是 `cuda`（GPU） | 跨设备运算直接报错，第 5 章专门讲 |

`shape` 返回的 `torch.Size([2, 2])` 你就当元组 `(2, 2)` 读：第 0 维长度 2（行数），第 1 维长度 2（列数）。

> ⚠️ **易踩坑：** `shape` 是属性不是函数，写 `t.shape` 而不是 `t.shape()`。dtype、device 同理。写成 `t.shape()` 会报 `TypeError: 'torch.Size' object is not callable`。

---

## 2.4 逐元素加法：`add`

第二个函数（参考答案）：

```python
def add(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """逐元素相加（形状必须能广播）。"""
    return a + b
```

就这？就这。**逐元素相加**的意思是：对应位置的数两两相加，`[[1,2],[3,4]] + [[10,20],[30,40]] = [[11,22],[33,44]]`。张量的 `+` 天生就是这么定义的——这正是"把它当 numpy 用"的第一个甜头。

测试里用的是 `tb.add(a, b)`，也就是考你的 `llmlab` 版本。你写 `return a + b` 就能过。

---

## 2.5 矩阵乘法：`matmul` 和 `@` 运算符

第三个函数：

```python
def matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """矩阵乘法：a 的列数必须等于 b 的行数。"""
    return a @ b
```

`@` 是 Python 专门为**矩阵乘法**准备的运算符（不是装饰器，虽然长得像）。`a @ b` 就是 matrix-intuition 里你算了无数遍的"行乘列"：

$$
\begin{aligned}
\begin{bmatrix} 1 & 2 \\\\ 3 & 4 \end{bmatrix}
\begin{bmatrix} 5 & 6 \\\\ 7 & 8 \end{bmatrix}
=
\begin{bmatrix} 1 \times 5 + 2 \times 7 & 1 \times 6 + 2 \times 8 \\\\ 3 \times 5 + 4 \times 7 & 3 \times 6 + 4 \times 8 \end{bmatrix}
=
\begin{bmatrix} 19 & 22 \\\\ 43 & 50 \end{bmatrix}
\end{aligned}
$$

回忆 matrix-intuition 的心法：**矩阵 = 变换**。`a @ b` 的几何含义是"先做 b 这个变换，再做 a 这个变换"的复合。神经网络每一层就是一次 `x @ W`——用权重矩阵 $W$ 把输入向量变换到新的空间。

形状规则一句话：**`a` 是 `(m, k)`，`b` 是 `(k, n)`，结果 `(m, n)`**——中间那个 k 必须一致，它就是被"点积吃掉"的维度。

> ⚠️ **易踩坑：** `a * b`（星号）是**逐元素**乘法，`a @ b`（at 号）才是**矩阵**乘法，两个完全不同！测试里手算的 `[[19, 22], [43, 50]]` 是矩阵乘法的结果；你要是用 `*`，得到的是 `[[5, 12], [21, 32]]`，直接挂。这个坑会陪伴你整个 18 周。

---

## 2.6 测试在检查什么：读一读 `test_make_tensor`

回头读测试（`tests/test_w01_torch_basics.py`），以后每周你都要先读测试再动手——测试就是需求说明书：

```python
def test_make_tensor(mod):
    tb = mod("torch_basics")                       # 按 IMPL 加载你的模块（第 1 章讲过）
    t = tb.make_tensor([[1, 2], [3, 4]])
    assert isinstance(t, torch.Tensor)             # ① 返回值必须是 torch 张量
    assert t.dtype == torch.float32                # ② dtype 必须是 float32
    assert t.shape == (2, 2)                       # ③ 形状必须是 (2, 2)
    np.testing.assert_allclose(t.numpy(), [[1, 2], [3, 4]])  # ④ 数值必须对
```

四句 `assert` 就是四条验收标准。两个新面孔：

- **`isinstance(t, torch.Tensor)`**：Python 内置函数，"t 是不是 torch.Tensor 类型"。
- **`t.numpy()`**：把 torch 张量**转回** numpy 数组，方便用 numpy 的检查工具 `assert_allclose`（"所有元素近似相等"，all close）。torch ↔ numpy 这一来一回，本周天天见。

现在轮到你了：把 `llmlab/torch_basics.py` 里前三个函数的 `raise NotImplementedError(...)` 换成实现（各一行），然后：

```bash
make sync
bash scripts/gpu_pytest.sh w01
```

预期变化：13 个红里，前 3 个测试（`test_make_tensor`、`test_add`、`test_matmul`）变绿，剩下 10 个还红——**红灯变少就是进步**，剩下的红是第 3、4、5 章的课表。

> 📌 **划重点：** tensor ≈ numpy 数组 + 两个超能力（住 GPU、会求导）。拿到任何张量先问三张身份证：dtype / shape / device。`+` 是逐元素加，`@` 是矩阵乘，`*` 是逐元素乘——别搞混。

---

## 动手练习

1. 实现 `llmlab/torch_basics.py` 里的 `make_tensor` / `add` / `matmul`（各一行），sync 后跑 `bash scripts/gpu_pytest.sh w01`，确认前 3 个测试变绿。
2. 思考题（纸笔）：`a` 的形状是 `(3, 5)`，`b` 的形状是 `(5, 2)`，`a @ b` 的形状是什么？那 `b @ a` 呢，能算吗？
3. 思考题（纸笔）：下面两个运算结果一样吗？为什么？
   - `torch.tensor([[1, 2], [3, 4]]) * torch.tensor([[2, 2], [2, 2]])`
   - `torch.tensor([[1, 2], [3, 4]]) @ torch.tensor([[2, 2], [2, 2]])`

## 参考答案

第 1 题的实现见 `reference/torch_basics.py` 同名函数（卡住 20 分钟再看，看完合上书自己重写）。

第 2 题：`a @ b` 形状 `(3, 2)`（中间的 5 被点积吃掉）；`b @ a` 不能算——`b` 的列数 2 ≠ `a` 的行数 3，会报 shape 不匹配的错误。

第 3 题：不一样。`*` 是逐元素乘：`[[2, 4], [6, 8]]`；`@` 是矩阵乘（行乘列）：`[[6, 6], [14, 14]]`。这正是 2.5 节那个"易踩坑"。

---

张量造出来了，加法和矩阵乘也会了。下一章解锁张量最常用（也最容易错）的技能：**广播（broadcasting）**，顺便把"点积 = 相似度"接到 attention 的大门上。

👉 **[第 3 章：张量运算与广播](./03-张量运算与广播.md)**

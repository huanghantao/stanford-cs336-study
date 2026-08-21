# 第 5 章：动手实战——torch_basics 全绿

> 本章你将：
> - 写下最后三个函数：`causal_mask`（不许偷看未来）、`gpu_available`、`to_device`；
> - 把 12 个函数的思路完整过一遍，跑 `bash scripts/gpu_pytest.sh w01` 到 13 个测试全绿；
> - 拿到一张"常见报错速查表"，以后红灯先查表。

---

## 5.1 `causal_mask`：不许偷看未来

语言模型训练时有个根本矛盾：训练数据里"未来"是现成的（整篇文章都在），但模型干活时（生成）是一个词一个词往外蹦，**它看不到未来**。如果训练时让它偷看了未来，考试（生成）时就会露馅——模型学的是"照着答案抄"，不是"自己猜"。

解决办法：在 attention 算相似度时，给"未来位置"的分数盖上一块布。这块布就是**因果掩码（causal mask）**——一个 $n \times n$ 的布尔矩阵，第 $i$ 行标记"第 $i$ 个词允许看哪些位置"：只允许看自己和自己之前的（位置 $0 \dots i$）。

参考答案：

```python
def causal_mask(n: int) -> torch.Tensor:
    """n×n 的因果掩码（下三角为 True）：第 i 行只允许看 0..i 这些位置。"""
    return torch.tril(torch.ones(n, n, dtype=torch.bool))
```

从里往外拆：

1. **`torch.ones(n, n, dtype=torch.bool)`**：造一个 $n \times n$ 全是 1 的张量，dtype 是布尔型（`True`/`False`，1 会被转成 `True`）。
2. **`torch.tril(...)`**：tril = **tri**angle **l**ower，"保留下三角"。对角线及其左下方保留原值，右上方清零（布尔型里就是变 `False`）。

$n = 4$ 时结果长这样（测试里的 `m.sum(dim=-1)` 就是在数每行有几个 `True`：恰好 1、2、3、4 个）：

```text
[[ True, False, False, False],    # 第 0 个词：只能看位置 0
 [ True,  True, False, False],    # 第 1 个词：能看 0, 1
 [ True,  True,  True, False],    # 第 2 个词：能看 0, 1, 2
 [ True,  True,  True,  True]]    # 第 3 个词：能看 0, 1, 2, 3
```

测试还顺手教了你两个取值小技巧：

- `m[0, 1]`：用方括号按 (行, 列) 索引，取单个元素；
- `.item()`：把"只装一个数的张量"变成普通 Python 数（`tensor(False)` → `False`）。

> 📌 **AI 联系：** Week 6 第 3 章你会把这块布真正盖上去：算完 $QK^T$ 相似度后，把掩码为 `False` 的位置填成 $-\infty$，softmax 之后这些位置的概率就是 0——"未来"被彻底屏蔽。今天你造布，Week 6 盖布。GPT 的"G"（generative，一次生成一个词）就建立在这块布上。

---

## 5.2 设备：`gpu_available` 和 `to_device`

第 2 章说过，张量三张身份证之一是 `device`——数据住在 CPU 还是 GPU。最后两个函数就是管这件事的。

```python
def gpu_available() -> bool:
    """本机有没有可用的 CUDA GPU。"""
    return torch.cuda.is_available()
```

`torch.cuda.is_available()`：问 PyTorch"这台机器上有能用的 NVIDIA GPU 吗"。CUDA 是 NVIDIA GPU 的编程平台的名字，你在 torch 里看到 `cuda` 就等于"GPU"。在你的 Mac 上跑它会返回 `False`，在 GPU 服务器上返回 `True`——所以测试只检查"返回的是个布尔值"（`isinstance(..., bool)`），不检查具体是哪台机器。

```python
def to_device(x: torch.Tensor, device: str | None = None) -> torch.Tensor:
    """把张量搬到指定设备；不传 device 时自动选 cuda（没有则 cpu）。"""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return x.to(device)
```

逐行讲：

1. **`device: str | None = None`**：类型标注里的 `str | None` 读作"字符串**或者** None"（`|` 是"或"，Python 3.10 的新写法）。配合默认值 `None`：调用者可以不传这个参数。
2. **前两行**："没指定设备？那就自动选——有 GPU 用 `cuda`，没有用 `cpu`。"这是深度学习代码的标准开场白。
3. **`x.to(device)`**：把张量搬到指定设备上。`.to()` 是张量的"搬家公司"，返回一个**新张量**（原张量不动）。

> ⚠️ **易踩坑：** 两个张量做运算（加、乘、`@`……）时**必须住在同一个设备上**，一个 cpu 一个 cuda 会直接报 `RuntimeError: Expected all tensors to be on the same device`。以后遇到这句报错，第一反应：检查谁忘了 `.to(device)`。

> 💡 **你可能会问：既然 Mac 上没有 GPU，为什么要学这两行？**
>
> 因为你的代码是在 GPU 服务器上跑的！`to_device` 写的"自动选"逻辑，就是让你同一份代码在 Mac（cpu）和服务器（cuda）上都能跑。Week 8 的训练脚本开头就有它。

---

## 5.3 全景：12 个函数一次过

到这里，12 个函数全部讲完。把它们按"它解决了什么问题"归堆，这就是你本周的战利品清单：

| 堆 | 函数 | 一句话 |
|---|---|---|
| **造张量** | `make_tensor` | 嵌套 list → float32 张量（记得指定 dtype） |
| **基本运算** | `add` / `matmul` | `+` 逐元素加；`@` 矩阵乘（中间的维度被点积吃掉） |
| **形状与广播** | `row_sums` / `broadcast_add_row` / `l2_normalize_rows` | `dim=-1` 沿最后一维；广播从右往左对齐；`keepdim=True` 保住广播资格 |
| **相似度** | `cosine_matrix` | 单位化 + `@` + `.T` = 两两余弦相似度 = attention 骨架 |
| **掩码** | `causal_mask` | `torch.tril` 下三角，不许偷看未来 |
| **自动求导** | `sum_of_squares` / `value_and_grad` | 三步曲：挂追踪器 → 前向 → `backward()`，梯度在 `.grad` |
| **设备** | `gpu_available` / `to_device` | 有 GPU 用 GPU，`.to()` 搬家 |

---

## 5.4 收官：跑绿全部 13 个测试

老流程，肌肉记忆：

```bash
make sync                          # 1. 代码送上服务器
bash scripts/gpu_pytest.sh w01     # 2. 考你写的实现
```

这一次，你等的是这个画面：

```text
tests/test_w01_torch_basics.py .............     [100%]

13 passed in 2.31s
```

13 个绿点——和第 1 章参考答案替你占的位置**一模一样**，但现在每一行代码都是你写的。截图留念，这是 18 周的第一个里程碑。

---

## 5.5 常见报错速查表

红灯别慌，先对表（这张表 18 周通用，建议收藏）：

| 报错关键词 | 病因 | 处方 |
|---|---|---|
| `NotImplementedError: TODO` | 还有函数没实现 | 正常！那是课表，继续往下写 |
| `assert t.dtype == torch.float32` | 造张量时没指定 dtype | `torch.tensor(data, dtype=torch.float32)` |
| `The size of tensor a (X) must match the size of tensor b (Y)` | 形状对不上：广播规则不满足，或矩阵乘法中间维度不一致 | 打印两个张量的 `.shape`，用 3.1 节"从右往左对齐"检查 |
| `RuntimeError: ... device ...` | 两个张量一个 cpu 一个 cuda | 都 `.to(device)` 到同一个设备 |
| `element 0 of tensors does not require grad` | 对没挂追踪器的张量调了 `backward()` | 先 `requires_grad_(True)` |
| `grad can be implicitly created only for scalar outputs` | 对非标量调了 `backward()` | 先 `.sum()` 压成一个数 |
| `TypeError: 'torch.Size' object is not callable` | 把 `shape` 写成了 `shape()` | 属性不加括号：`t.shape` |
| 改了代码但测试结果没变 | 忘了 `make sync` | **改完必 sync，sync 完必测** |

> 📌 **划重点：** 本周你学会了 tensor 的造法、三张身份证、广播、自动求导三步曲、因果掩码和设备迁移——这是 PyTorch 的日常 80%。剩下的 20%（view、transpose、gather……）用到时现学。

---

## 动手练习

1. 实现最后三个函数 `causal_mask` / `gpu_available` / `to_device`，跑 `bash scripts/gpu_pytest.sh w01` 到 **13 passed**。这是本周的结业考试。
2. 纸笔题：画出 `causal_mask(3)` 的结果（用 T/F 简写 True/False），并回答：第 1 行允许看哪些位置？
3. 思考题（不写代码）：`test_to_device_roundtrip` 把张量搬到 `"cpu"` 再检查数值不变。如果我们在 GPU 服务器上写 `to_device(x)`（不传 device），会发生什么？为什么这个"自动选"逻辑对 Week 8 的训练脚本很重要？

## 参考答案

第 1 题实现见 `reference/torch_basics.py` 同名函数（卡住 20 分钟再看，看完合上书重写）。

第 2 题：

```text
[[T, F, F],
 [T, T, F],
 [T, T, T]]
```

第 1 行（第 1 个词）只允许看位置 0——它自己。

第 3 题：不传 device 时自动选 `cuda`（服务器有 GPU），张量被搬上 GPU。Week 8 训练时数据和模型都必须在 GPU 上才算得快，这个函数保证"同一份代码，Mac 调试用 cpu、服务器训练用 cuda"，不用改一行。

---

## 本周小结

- ✅ 张量 = 会求导的 numpy 数组；拿到手先问 dtype / shape / device。
- ✅ 广播：从右往左对齐，1 可以变成任何数；`dim=-1` 是最后一维；`keepdim=True` 保住广播资格。
- ✅ 导数 = 变化率，梯度 = 每个输入的变化率，链式法则 = 变化率沿途相乘；三步曲：挂追踪器 → 前向 → `backward()`。
- ✅ `cosine_matrix` 是 attention 的骨架，`causal_mask` 是 GPT 不许偷看未来的布——Week 6 见。
- ✅ 工作流肌肉记忆：改代码 → `make sync` → `bash scripts/gpu_pytest.sh wNN`。

下周，我们用这 12 个函数打底，造出**第一个真正的神经网络**：它会自己学会 XOR 函数——并且你将第一次亲眼看到"训练"这件事发生：loss 曲线往下掉。你在 matrix-intuition 里手算过的梯度，这次全部由 autograd 代劳。

👉 **[Week 2：第一个 PyTorch 神经网络](../week02/README.md)**

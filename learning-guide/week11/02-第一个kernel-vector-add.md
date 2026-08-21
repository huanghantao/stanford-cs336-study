# 第 2 章：第一个 kernel——vector add

> 本章你将：
> - 逐行读懂 `_add_kernel`：`tl.program_id` / `tl.arange` / `mask` / `tl.load` / `tl.store` 五个新零件全部拿下；
> - 理解"指针 + 偏移"这个 kernel 世界的通用语言；
> - 写出启动器 `vector_add`：准备输出、用 `triton.cdiv` 算 grid、用 `_add_kernel[grid](...)` 发射；
> - 亲手跑绿本周前两个测试，见证你写的代码第一次在 GPU 上执行。

---

## 2.1 任务：最朴素的 GPU 运算

vector add：两个一维张量逐元素相加，$out_i = a_i + b_i$。它简单到有点无聊——但这正是它适合当第一个 kernel 的原因：**没有算法上的分心，全部注意力都能放在 kernel 的"套路"上。**

先看测试（`tests/test_w11_triton.py`），测试就是需求说明书：

```python
def test_vector_add_small(mod):
    _skip()
    tk = mod("triton_kernels")
    a = torch.arange(10, device="cuda", dtype=torch.float32)
    b = torch.arange(10, 20, device="cuda", dtype=torch.float32)
    out = tk.vector_add(a, b)
    assert torch.equal(out, a + b)
```

需求：`vector_add` 接收两个 CUDA 张量，返回它们的和，结果必须**精确等于** `a + b`。第二个测试 `test_vector_add_non_multiples_of_block` 用长度 5003 的张量——5003 不是 1024 的整数倍，专门考验你处理"最后一块不满"的能力（第 1 章练习 2 已经剧透了）。

`vector_add` 这个函数要干两件事，也就是所有 Triton 程序的固定两段式：

1. **kernel（`_add_kernel`）**：在 GPU 上跑的模板，描述"一个 program 干什么"；
2. **启动器（`vector_add`）**：在 CPU 上跑的普通 Python 函数，负责准备数据、决定派多少个 program、把 kernel 发射出去。

---

## 2.2 kernel 逐行讲：五行代码，五个新世界

参考答案（`reference/triton_kernels.py`）的 kernel 全文如下，我们一行一行过：

```python
@triton.jit
def _add_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    """每个 program 负责 BLOCK_SIZE 个元素：算出自己管哪段 → 读 → 加 → 写。"""
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x + y, mask=mask)
```

### 第 1 行：`pid = tl.program_id(axis=0)`

**"我是几号 program？"** 上一章说过：所有 program 跑同一份代码，唯一的区别是编号。`tl.program_id(axis=0)` 就是去拿自己的编号，从 0 开始数。`axis=0` 是因为 grid 可以是多维的（本章是一维阵容，只有第 0 轴，下一章也还是一维——program 0、1、2……排一排）。

整个 kernel 的"分工"都建立在这个编号上。

### 第 2 行：`offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)`

**"我管哪段？"**——算出本 program 负责的元素的**下标列表**。

`tl.arange(0, BLOCK_SIZE)` 和 Python 的 `range` / numpy 的 `arange` 一个意思：生成 `[0, 1, 2, ..., BLOCK_SIZE-1]` 这串数。设 `BLOCK_SIZE = 1024`：

- program 0：`offsets = 0 * 1024 + [0..1023] = [0, 1, ..., 1023]`
- program 1：`offsets = 1 * 1024 + [0..1023] = [1024, 1025, ..., 2047]`
- program $k$：`offsets = [1024k, ..., 1024k + 1023]`

注意 `offsets` 不是一个数，是**一个 1024 维的"向量"**——Triton 的操作都是向量级的，`pid * BLOCK_SIZE + tl.arange(...)` 是一次向量运算（标量乘向量再加向量，和你熟悉的 numpy 广播一模一样）。

### 第 3 行：`mask = offsets < n_elements`

**"哪些下标是合法的？"**——**掩码（mask）**，一个布尔向量。

为什么要它？回到那个 5003 的例子：$5003 = 4 \times 1024 + 907$，需要 5 个 program，但最后一个 program 的 `offsets` 是 `[4096, ..., 5119]`——其中 5003 到 5119 这 117 个下标**超出了数组边界**！真去读那些位置，就是显存越界访问：轻则读到垃圾数据，重则整个 kernel 崩溃。

`offsets < n_elements` 逐元素比较，得到一个布尔向量：下标 < 5003 的位置是 `True`（合法），否则是 `False`（越界）。接下来的 load 和 store 都带上它："只动合法的位置"。

> ⚠️ **易踩坑：** **mask 忘了写 = 越界访问**，这是 Triton 新手第一大坑。只要 `n_elements` 不保证是 `BLOCK_SIZE` 的整数倍（工程上几乎永远不保证），mask 就是必需品，不是装饰品。

### 第 4、5 行：`x = tl.load(x_ptr + offsets, mask=mask)`

**"把我那段的数读进来。"**

`x_ptr` 是张量 `a` 在显存里的**起始地址（指针）**；`x_ptr + offsets` 是**指针加偏移**：对每个下标 $i$，得到"起始地址往后数 $i$ 个元素"的地址。`tl.load` 按照这 1024 个地址，一次性从显存把 1024 个数搬进芯片——一次**向量化的批量读取**。`mask=mask` 告诉它：越界的位置别读（被 mask 掉的位置在 `x` 里是不确定值，反正我们也不会把它写回去）。

`y` 同理。现在 `x` 和 `y` 是两个 1024 维向量，躺在 SM 的高速存储里。

### 第 6 行：`tl.store(out_ptr + offsets, x + y, mask=mask)`

**"算好，写回去。"** `x + y` 是逐元素向量加法（又是 numpy 手感）；`tl.store` 把结果按同样的地址写回显存，同样只写 mask 为 `True` 的位置。

五行合起来的完整图景：**每个 program 认领 1024 个下标 → 把越界的下标记出来 → 从显存读出两段数据 → 相加 → 写回显存。** 几百个这样的 program 同时跑完，整个数组就加完了。

> 💡 **你可能会问：`x_ptr + offsets` 里的"加法"单位是什么？加 1 是加 1 个字节吗？**
>
> 不是字节，是"元素"。Triton 知道张量的 dtype（比如 float32 = 4 字节），`x_ptr + i` 自动按"第 $i$ 个元素"换算地址。这也是启动器里必须先 `.contiguous()` 的原因之一——只有元素在显存里**紧挨着排**，"起始地址 + 下标"这套算术才成立（2.4 节细讲）。

---

## 2.3 启动器逐行讲：CPU 侧的准备工作

kernel 是"士兵手册"，启动器是"指挥部"——普通 Python 函数，跑在 CPU 上：

```python
def vector_add(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Triton 版逐元素加法（输入需为一维、CUDA 张量）。"""
    assert a.is_cuda and b.is_cuda and a.shape == b.shape
    a = a.contiguous()
    b = b.contiguous()
    out = torch.empty_like(a)
    n = a.numel()
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n, BLOCK_SIZE),)
    _add_kernel[grid](a, b, out, n, BLOCK_SIZE=BLOCK_SIZE)
    return out
```

逐行讲：

1. **`assert a.is_cuda and b.is_cuda and a.shape == b.shape`**：防御性检查。kernel 只能在 GPU 上跑，张量必须住在 CUDA 上；形状不同没法逐元素加。一句话把两类低级错误挡在门外，报错信息比 kernel 内部炸掉友好得多。
2. **`a = a.contiguous()`**：**保证元素在显存里紧挨着排**。torch 张量经过切片、转置后，底层数据可能是"跳着存"的（非连续），此时"起始地址 + 下标"的算术就错了。`.contiguous()` 检查是否连续：已连续则原样返回，不连续则复制一份连续的出来。 cheap 保险，必须上。
3. **`out = torch.empty_like(a)`**：在显存里申请一块和 `a` 同形状同 dtype 的输出空间。"empty"表示里面的初始值是垃圾——没关系，kernel 会把每个位置都写掉。`empty_like` 是"照这个样子来个空的"。
4. **`n = a.numel()`**：元素总数（number of elements）。一维张量就是它的长度。
5. **`BLOCK_SIZE = 1024`**：每个 program 管 1024 个元素。1024 是经验值（2 的幂、大小适中），第 4 章会聊怎么选。
6. **`grid = (triton.cdiv(n, BLOCK_SIZE),)`**：**算阵容——派几个 program？** `triton.cdiv` 是 ceiling division（向上取整除法）：

$$
\text{cdiv}(n, b) = \left\lceil \frac{n}{b} \right\rceil = \left\lfloor \frac{n + b - 1}{b} \right\rfloor
$$

   $n = 5003, b = 1024$：$\lceil 5003 / 1024 \rceil = 5$，和 2.2 节手算一致。外面套个括号写成 `(5,)`——grid 是个**元组**，每个维度一个数（本章一维，就一项）。
7. **`_add_kernel[grid](a, b, out, n, BLOCK_SIZE=BLOCK_SIZE)`**：**发射！** 这行语法很怪，专门解释：
   - `_add_kernel[grid]` 不是"取下标"——它是 Triton 发明的**启动语法**，读作"以 grid 这个阵容启动这个 kernel"；
   - 后面括号里是普通传参：`a, b, out` 是 torch 张量，Triton 会自动取出它们的显存地址传给 `x_ptr, y_ptr, out_ptr`（你不用手动取指针）；`n` 是普通整数；`BLOCK_SIZE=BLOCK_SIZE` 按名字传给那个 `tl.constexpr` 参数。
   - 这行执行时：第一次会先编译 kernel（稍慢），然后把 grid 个 program 扔进 GPU 的任务队列。**注意它是异步的**——CPU 发射完立刻返回，GPU 在后台干活（Week 10 计时要先 `synchronize`，就是因为这个）。

> 📌 **AI 联系：** 你刚写的这个"两段式"（kernel + 启动器）是所有手写 kernel 的通用骨架，包括下周的 FlashAttention——那边只是 kernel 内部从"加一个数"变成"算一整块 attention"，启动器从"一维 grid"变成"按 batch × 头 × 分块"的三维 grid。骨架不变。

---

## 2.4 动手：让前两个测试变绿

打开 `llmlab/triton_kernels.py`，把 `_add_kernel` 和 `vector_add` 里的 `raise NotImplementedError("TODO ...")` 换成你的实现。战场文件里的 docstring 已经给了提示，先自己写，卡住再回头看 2.2 / 2.3 节。

写好后（服务器开机状态下）：

```bash
make sync
bash scripts/gpu_pytest.sh w11
```

预期输出类似：

```text
tests/test_w11_triton.py ..FF                                 [100%]
2 passed, 2 failed
```

- 前两个 `..`：`test_vector_add_small` 和 `test_vector_add_non_multiples_of_block` 绿了——**你的代码第一次在 GPU 上执行成功**；
- 后两个 `FF`：softmax 测试挂在 `NotImplementedError`——正常，那是下一章的内容。红灯变少就是进步。

> ⚠️ **易踩坑：** 如果测试全部 skip 并提示"需要 CUDA GPU"，说明你在没有 GPU 的机器上跑（比如你的 Mac）。本周测试**只能**在 GPU 服务器上跑：`make sync` 之后用 `bash scripts/gpu_pytest.sh w11`（这个脚本内部会 ssh 到服务器执行）。

> 📌 **划重点：** kernel 五行套路 = 拿编号（`program_id`）→ 算下标（`pid * BLOCK + arange`）→ 做掩码（`offsets < n`）→ 批量读（`tl.load`，带 mask）→ 批量写（`tl.store`，带 mask）。启动器四件事 = 检查与连续化 → 申请输出 → `cdiv` 算 grid → `kernel[grid](...)` 发射。

---

## 动手练习

1. 实现 `llmlab/triton_kernels.py` 里的 `_add_kernel` 和 `vector_add`，sync 后跑 `bash scripts/gpu_pytest.sh w11`，确认前两个测试变绿。
2. 思考题（纸笔）：$n = 3000$，`BLOCK_SIZE = 1024`。grid 是几？最后一个 program 的 `offsets` 里，合法（mask 为 `True`）的有几个？如果把 mask 那行删掉，最后一个 program 会访问到的最大下标是多少，会发生什么？
3. 思考题：有人提议"把 `BLOCK_SIZE` 设为 1，一个 program 管一个元素，多简单"。这个方案能跑吗？为什么很浪费？（提示：一个 program 至少占一个 Block 的调度开销；回忆 Week 10 说的"GPU 靠大批量并行摊薄开销"。）

## 参考答案

第 1 题实现见 `reference/triton_kernels.py` 的 `_add_kernel` 与 `vector_add`（卡住 20 分钟再看，看完合上书自己重写）。

第 2 题：grid $= \lceil 3000 / 1024 \rceil = 3$ 个 program。最后一个 program（pid = 2）的 offsets 是 $[2048, 3071]$，其中合法的（< 3000）有 $3000 - 2048 = 952$ 个。删掉 mask 后它会访问到最大下标 3071——越界 72 个元素：读到显存里不属于这个张量的数据并**把它们加进显存里别的位置**，轻则结果错、重则损坏其他张量或 kernel 崩溃。这就是 mask 存在的意义。

第 3 题：能跑（逻辑上没错），但巨慢。每个 program 只做一次加法，却要吃掉一次 Block 调度的全部开销；$n$ 个元素就要 $n$ 个 program，调度成本淹没了一切。GPU 的正确用法是"每个 program 干一大块活"，让成千上万的**数据元素**并行，而不是让程序数量爆炸。

---

第一个 kernel 跑通了！但你可能注意到了：vector add 的每个 program 只做了"读两个数、加一个数"这点小事。下一章升级：写一个有**真实算法含量**的 kernel——按行 softmax，把 Week 6 学过的数值稳定技巧搬到 GPU 上。

👉 **[第 3 章：第二个 kernel——按行 softmax](./03-第二个kernel-按行softmax.md)**

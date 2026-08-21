# 第 1 章：CUDA 编程模型启蒙

> 本章你将：
> - 看懂 CPU 指挥 GPU 干活的完整流程：准备数据 → 启动 kernel → 取回结果；
> - 建立 grid / block / thread 三层"编制"的直觉（配本周第一张图）；
> - 理解 kernel 的本质：**一大批 program 同时跑同一份代码，各自管一小块数据**；
> - 明白为什么选 Triton 入门，并用 10 分钟学会 `@triton.jit` 这个装饰器语法。

---

## 1.1 动机：你已经会"用"GPU 了，为什么还要学"指挥"GPU？

Week 1 你就把张量搬上了 GPU（`to_device`），之后每一周 `a + b`、`a @ b` 都在 GPU 上跑得飞快。慢着——你有没有想过一个问题：

**当你在 Python 里写下 `a + b` 时，GPU 上那几千个小核，是怎么知道该干什么的？**

答案是：PyTorch 在你看不见的地方，替你写好并发射了一小段**在 GPU 上运行的程序**，这段程序有个专门的名字——**kernel（内核）**。每调用一次 torch 运算，PyTorch 就从自己的"kernel 仓库"里挑一个现成的，配上你的数据，扔给 GPU 执行。

那本周为什么要自己写 kernel？三个理由：

1. **torch 的仓库不是万能的。** 有些操作组合 torch 没有现成 kernel，只能拆成好几步做，每步都要把中间结果写回显存再读回来——白白浪费带宽（Week 10 说过，访存常常比计算贵）。
2. **融合（fusion）能省大钱。** 把一个复杂操作**整个写进一个 kernel**，中间结果不出芯片，又快又省显存。下周的 FlashAttention 就是靠这一招把 attention 的显存占用从 $O(T^2)$ 压到 $O(T)$。
3. **看懂别人在干什么。** PyTorch 2.x 的 `torch.compile`、vLLM 这些工业界工具，底层都是 Triton kernel。学会写，你就从"用户"变成了"看得懂源码的人"。

> 📌 **AI 联系：** 你 Week 7 组装的 GPT，每一层都是一串 kernel 的接力：matmul kernel → softmax kernel → RMSNorm kernel……大模型推理/训练的快慢，很大程度上就是这些 kernel 写得好不好。FlashAttention 一个 kernel 的改进，就让全世界训练长上下文模型的成本降了一大截。

---

## 1.2 三层编制：grid、block、thread

回忆 Week 10 的硬件图景（[为什么 GPU 适合矩阵乘](../week10/01-为什么GPU适合矩阵乘.md)）：CPU 是几个强壮的大核，GPU 是几千个弱小但便宜的小核，分成一组一组的 **SM（流式多处理器）**，每个 SM 有自己的一块小 SRAM。问题来了：几千个核，怎么组织起来干活？

CUDA 的答案是一套**三层编制**，看本周第一张图：

![CUDA 编程模型：Grid → Block → Thread](../../figures/out/w11d1_grid_block.png)

从左到右读这张图：

1. **CPU（Host，主机）**：负责"后勤"——把数据从内存拷到显存，然后**启动 kernel**（图里那句 `<<<grid, block>>>` 是 CUDA C 的启动语法，意思是用这么大的阵容发射），最后把结果取回来。CPU 自己不碰计算。
2. **Grid（网格）**：一次 kernel 启动，GPU 上要完成的**全部任务的阵容**。图里的 Grid 由 $2 \times 2 = 4$ 个 Block 组成。
3. **Block（线程块）**：Grid 里的小分队，**每个 Block 整体被分配到一个 SM 上执行**。Block 是"资源分配"的单位。
4. **Thread（线程）**：Block 里的小格，是**最小的执行单位**。同一个 Block 里的线程共享这个 SM 的 SRAM（shared memory，共享内存），还能互相同步、协作。

用 Week 10 的内存层级串一遍：数据躺在显存（HBM）里 → kernel 启动后，各 Block 把自己要用的数据搬进 SM 的 SRAM → 线程们在 SRAM 上飞快计算 → 结果写回显存。

> 💡 **你可能会问：为什么要搞三层，直接"几千个线程平铺"不行吗？**
>
> 因为硬件就是分组的：只有**同一个 SM 上**的线程才能共享 SRAM、才能高效同步。Block 这层编制就是把"哪些线程在同一台 SM 上"暴露给程序员——你把需要互相协作的工作放进同一个 Block，硬件就保证它们住在一起。Grid 则是"全部任务"的顶层视图。

> 📌 **划重点：** 一次 kernel 启动 = 一个 Grid = 若干 Block = 更多 Thread。Block 住 SM，Block 内线程共享 SRAM 可协作；Block 之间默认互不通信、谁先跑完都行。

---

## 1.3 kernel 的心法：一份代码，千军万马

学 CPU 编程时，你的思维是"一条指令流从头跑到尾，循环一千次就转一千圈"。GPU kernel 的思维完全不同：

> **你只写"一个 worker 该干什么"，然后硬件让几百几千个 worker 同时跑这份代码。**

以 vector add（两个长度为 $n$ 的向量逐元素相加）为例。CPU 版本你会写循环：

```python
for i in range(n):          # CPU 思维：一个一个来
    out[i] = a[i] + b[i]
```

kernel 思维是：把 $n$ 个元素切成若干块，**每个 program（一个执行单位）认领一块**，同时开工：

```text
program 0: 管元素 0 ~ 1023
program 1: 管元素 1024 ~ 2047
program 2: 管元素 2048 ~ 3071
...（全部同时跑）
```

每个 program 跑的是**同一份代码**，唯一的区别是它拿到的**编号**不同——它用自己的编号算出"我管哪段"，然后读、算、写。这种"同一指令、不同数据"的玩法叫 **SIMT（Single Instruction, Multiple Threads，单指令多线程）**，是 GPU 威力的来源：$n$ 个元素的加法，理想情况下耗时和"加一个元素"差不多——因为大家是同时做的。

这和 Week 10 呼应上了：GPU 适合矩阵乘，正是因为矩阵乘是一堆**互相独立**的乘加——每个输出元素都可以交给一个 program 单独算，不用等别人。

> ⚠️ **易踩坑：** "同时跑同一份代码"意味着 kernel 里**没有全局执行顺序**。你不能假设 program 0 比 program 5 先跑完，所以一个 program 绝不能去读"另一个 program 还没写完的结果"——这是 GPU 编程最容易翻车的思维方式差异。本周的两个 kernel 都被刻意设计成"每个 program 只管自己的输入输出，互不依赖"。

---

## 1.4 为什么是 Triton：站在 block 的高度写代码

传统 CUDA C 编程，你要在**线程（thread）**层面思考：算全局线程编号、安排哪些线程搬数据进 SRAM、手动同步……一个入门 kernel 光样板代码就几十行，极其劝退。

**Triton** 是 OpenAI 开源的一个 Python 库，它把抽象层级抬高了一档：

| | CUDA C | Triton |
|---|---|---|
| 思考单位 | 单个 thread | 一个 **program**（≈ 一个 Block 干的事） |
| 数据操作 | 一个线程搬一个数 | 一次操作**一块**数据（向量级别的 load/store） |
| 线程安排 | 手写 | 编译器自动安排 |
| 语言 | C++ | Python |
| 性能 | 上限最高 | 常常打平手写 CUDA |

也就是说，在 Triton 里你连 thread 都不用管：**你只描述"一个 program 怎么处理它那一块数据"**（比如"把 1024 个元素读进来，相加，写回去"），编译器替你把这个 program 分配到 Block、把向量操作拆给线程。1.3 节的心法——"写清楚一个 program 干什么"——在 Triton 里就是字面意思。

> 📌 **AI 联系：** Triton 不是玩具。PyTorch 2.x 的 `torch.compile` 会把你的模型自动编译成 Triton kernel；FlashAttention 的官方实现、vLLM 的推理 kernel 也都是 Triton 写的。学会它，现代 LLM 系统的高性能代码你就都读得懂了。

---

## 1.5 10 分钟学会装饰器：`@triton.jit`

打开战场文件 `llmlab/triton_kernels.py`，第一眼就会看到这个陌生的写法：

```python
@triton.jit
def _add_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    ...
```

函数头顶上那个 `@triton.jit` 是什么？这是 Python 的**装饰器（decorator）**语法，一分钟就能讲明白。

**装饰器 = 给函数包一层外壳。** 下面两种写法完全等价：

```python
@外壳
def f():
    ...

# 等价于：
def f():
    ...
f = 外壳(f)      # 定义完之后，立刻把 f 塞进"外壳"里过一遍，再放回 f 这个名字
```

"外壳"本身是另一个函数（或可调用对象），它接收你的函数，返回一个**加工过的新对象**。经典例子——一个给任何函数计时的装饰器：

```python
import time

def timed(func):                      # 外壳：接收一个函数
    def wrapper(*args, **kwargs):     # 返回的新函数：先掐表，再干活
        t0 = time.perf_counter()
        result = func(*args, **kwargs)
        print(f"耗时 {time.perf_counter() - t0:.4f} 秒")
        return result
    return wrapper

@timed
def slow():
    time.sleep(0.1)

slow()        # 实际跑的是 wrapper：打印"耗时 0.10xx 秒"
```

`@triton.jit` 干的事，本质上一样，只是"加工"得更猛：**它把你的 Python 函数变成一个"待编译的 kernel 对象"**。jit 是 just-in-time（即时编译）的缩写——你第一次启动这个 kernel 时，Triton 才把函数体编译成 GPU 机器码，缓存起来，以后直接复用。

所以下面这段代码：

```python
@triton.jit
def _add_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    """每个 program 负责 BLOCK_SIZE 个元素：算出自己管哪段 → 读 → 加 → 写。"""
    ...
```

你要这样读：**"这个函数不是普通 Python 函数，它不会被 Python 逐行执行——它是一份'模板'，Triton 会把它编译成 GPU 代码，然后让几千个 program 在 GPU 上同时跑它。"**

三个细节先混个脸熟，下一章逐个细讲：

1. **参数里的 `x_ptr`**：不是张量本身，是**指针（pointer）**——"数据在显存里的门牌号"。kernel 里靠"门牌号 + 偏移"去显存里搬数据。
2. **`BLOCK_SIZE: tl.constexpr`**：类型标注 `tl.constexpr` 表示这个参数是**编译期常量**——编译 kernel 时它的值就被焊死了（编译器好根据它做优化），运行时不能再变。
3. **函数名开头的下划线 `_`**：Python 约定俗成的"内部实现"标记——`_add_kernel` 是给 `vector_add` 这个对外函数内部用的，读者（和测试）只调用 `vector_add`。

> 💡 **你可能会问：kernel 编译慢吗？每次跑都要编译？**
>
> 只有**第一次**启动（以及参数组合变化时）才编译，通常零点几秒到几秒；编译结果会缓存，之后启动就是纯执行。所以你跑测试时，第一个测试会稍慢——那是编译开销，不是 kernel 慢。

> 📌 **划重点：** kernel = 被 `@triton.jit` 标记的"模板函数"，启动时才编译成 GPU 代码；装饰器就是"定义完函数立刻塞给外壳加工一遍"；Triton 里你只写"一个 program 干什么"，线程交给编译器。

---

## 动手练习

1. 纸笔题：一个 Grid 有 128 个 Block，每个 Block 有 256 个 thread，这次 kernel 启动一共有多少个 thread？如果 GPU 有 80 个 SM，128 个 Block 能全部"同时"住上去吗？（凭直觉回答即可，不用精确）
2. 纸笔题：用 kernel 思维改写这句话——"给一个有 8000 个元素的数组每个元素加 1，每个 program 管 1024 个元素"，需要几个 program？最后一个 program 管几个元素？
3. 代码题（纯 Python，Mac 上就能跑）：不用任何第三方库，自己写一个装饰器 `@log_call`，让它装饰的函数每次被调用时打印"调用了 <函数名>"。提示：照 1.5 节 `timed` 的样子写。

## 参考答案

第 1 题：共 $128 \times 256 = 32768$ 个 thread。128 个 Block 超过 80 个 SM 的数量，装不下——硬件会分两波：先住 80 个，跑完的 SM 再接新的 Block（这正是"Block 之间无顺序"的原因之一）。

第 2 题：$8000 / 1024 \approx 7.8$，向上取整需要 **8** 个 program；前 7 个各管 1024 个，第 8 个管 $8000 - 7 \times 1024 = 832$ 个元素。这个"最后一块不满"的情况，就是下一章 mask（掩码）要解决的问题。

第 3 题：

```python
def log_call(func):
    def wrapper(*args, **kwargs):
        print(f"调用了 {func.__name__}")
        return func(*args, **kwargs)
    return wrapper

@log_call
def hello():
    print("你好")

hello()   # 先打印"调用了 hello"，再打印"你好"
```

卡住 20 分钟再看答案。`func.__name__` 是 Python 函数自带的属性，存着函数的名字。

---

模型立起来了，语法也备齐了。下一章真刀真枪：写出你人生中第一个 GPU kernel——vector add，每一行都讲透。

👉 **[第 2 章：第一个 kernel——vector add](./02-第一个kernel-vector-add.md)**

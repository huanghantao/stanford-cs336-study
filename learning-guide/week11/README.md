# 本周导读：Week 11 —— Triton 入门：用 Python 写 GPU kernel

> **本周定位：** 系统篇（Week 10–13）的第二周。上周你给 GPU 算了账（FLOPs、显存、带宽），知道了"为什么快、为什么慢"；本周你第一次**亲手写 GPU kernel**——用 Python 写，用 Triton 编译，在 GPU 上跑。
>
> **适合谁：** CUDA 零基础的人。你不需要会 C++，不需要会 CUDA C，甚至不需要知道线程怎么开——Triton 把这些都藏起来了，你只要会 Python 和上周的 GPU 硬件直觉。
>
> **承诺：** 本周结束时，你会亲手写出两个真正的 GPU kernel（vector add 和按行 softmax），4 个测试在 GPU 服务器上全部跑绿，并亲眼对比"你写的 kernel"和"PyTorch 官方实现"谁快谁慢。

---

## 本周要解决的三个问题

1. **模型：** CPU 是怎么指挥 GPU 干活的？grid / block / thread 这三层"编制"是什么？（第 1 章）
2. **写法：** 一个 kernel 到底长什么样？`tl.load` / `tl.store` / `mask` 这些新零件各管什么？（第 2、3 章）
3. **值不值：** 手写的 kernel 和 PyTorch 自带的比，快吗？什么时候值得自己写？（第 4 章）

## 一张图看懂本周

![CUDA 编程模型：Grid → Block → Thread](../../figures/out/w11d1_grid_block.png)

本周的心法就藏在这张图里：CPU（Host）把数据拷进显存，喊一声"启动 kernel"，GPU 上**几百几千个 program 同时跑同一份代码**，每个 program 只管自己的那一小块数据——你的全部工作就是写清楚"一个 program 该干什么"，剩下的交给硬件。第 2 章的"一个 program 管 1024 个元素"、第 3 章的"一个 program 管一整行"，都是这句话的实例。

## 目录

| 章节 | 一句话内容 |
|---|---|
| [第 1 章：CUDA 编程模型启蒙](./01-CUDA编程模型启蒙.md) | grid/block/thread 三层模型；kernel 是什么；`@triton.jit` 装饰器 10 分钟速成 |
| [第 2 章：第一个 kernel——vector add](./02-第一个kernel-vector-add.md) | `_add_kernel` 逐行讲：program_id → offsets → mask → load → store；启动器与 grid 计算 |
| [第 3 章：第二个 kernel——按行 softmax](./03-第二个kernel-按行softmax.md) | 一个 program 管一行；`other=-inf` 的 mask 填充；`tl.max`/`tl.sum` 归约 |
| [第 4 章：性能对比与调试](./04-性能对比与调试.md) | 用 Week 10 的 `time_operation` 对比 torch vs 手写 kernel；常见坑速查表；4 个测试全绿 |

## 学完你会得到什么

- 对 **CUDA 编程模型**的直觉：grid / block / thread 各是什么，kernel 启动时发生了什么。
- 两个你亲手写的 GPU kernel：**vector add**（分块逐元素）和**按行 softmax**（分块归约）——这两个套路覆盖了绝大多数手写 kernel 的形态。
- 一套判断能力：**什么时候值得自己写 kernel**（融合多个操作、省显存、torch 没有的操作），什么时候老老实实用 torch。
- Week 12 的直接地基：下周的 FlashAttention，就是"把 attention 整个融合成一个 kernel"，用到的套路和本周一模一样。

## 常用命令速查

```bash
make sync                        # 把 Mac 上的代码同步到 GPU 服务器
bash scripts/gpu_pytest.sh w11   # 在 GPU 上跑第 11 周测试（你的实现）
bash scripts/gpu_pytest.sh w11 reference   # 参考答案（应全绿）
```

> ⚠️ **易踩坑：** 本周测试**必须有 CUDA**——Triton kernel 只能在 GPU 上跑。在你的 Mac 上直接 `pytest` 会全部 skip（测试文件里写了 `pytest.skip("需要 CUDA GPU")`）。所以流程不变：Mac 写代码 → `make sync` → 服务器上跑 `bash scripts/gpu_pytest.sh w11`（服务器开机后再跑）。

> 💡 **你可能会问：为什么用 Triton 而不是 CUDA C？**
>
> CUDA C 是"手动挡"：你要自己管线程编号、共享内存、同步，一个入门 kernel 就能写出几十行样板代码。Triton 是"自动挡"：你用 Python 写"一个 program 处理一块数据"的逻辑，编译器替你安排线程、做优化——写出来的性能常常不输手写 CUDA。PyTorch 2.x 的 `torch.compile`、以及下周要学的 FlashAttention，底层都是 Triton kernel。第 1 章会细说。

准备好了吗？从 **[第 1 章：CUDA 编程模型启蒙](./01-CUDA编程模型启蒙.md)** 开始。

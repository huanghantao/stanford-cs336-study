# 第 2 章：all-reduce——把大家的梯度加起来

> 本章你将：
> - 说清 all-reduce 的语义：每个进程出一份张量，结束后**人人手里都是总和**；
> - 看懂环形 all-reduce（ring all-reduce）为什么通信量不随卡数膨胀；
> - 认识 `torch.distributed` 的最小用法：进程组、gloo/nccl 后端、集合点地址；
> - 亲手实现 `init_process_group_gloo` 和 `all_reduce_sum`，跑通第一个多进程测试。

---

## 2.1 问题：两份梯度，怎么"加起来"？

第 1 章的数据并行走到第 4 步卡住了：进程 0 手里有梯度 $g_A$，进程 1 手里有 $g_B$，**但它们各自活在自己的内存里**——进程 0 根本看不见 $g_B$。我们需要一个通信操作，效果必须是：

> **每个进程交出自己的张量，操作结束后，每个进程手里都拿到所有人的张量之和。**

这个操作有名字：**all-reduce**。"reduce" 是"归约"（很多个数合并成一个，比如求和、取最大），"all" 表示**结果人人有份**——这是它和它的两个亲戚的区别：

| 操作 | 效果 | 谁拿到结果 |
|---|---|---|
| `reduce` | 大家的张量求和 | **只有 0 号**拿到 |
| `broadcast` | 0 号把自己的张量发给大家 | 大家拿到 0 号的 |
| **all-reduce** | 大家的张量求和 | **人人**拿到和 |

数据并行要的正是第三种：每个副本都要用同一份总梯度更新自己，所以结果必须人手一份。

> 💡 **你可能会问：为什么不先 reduce 到 0 号、再 broadcast 回来？效果不一样吗？**
>
> 效果完全一样——reduce + broadcast 就是 all-reduce 的一种实现。但它是**天真的实现**：0 号要收 $N-1$ 份完整张量再发 $N-1$ 份，它的网卡成了全队瓶颈，而且卡越多越惨。下一节的环形实现，才是工业界真正用的。

---

## 2.2 环形 all-reduce：只和邻居说话的传话游戏

看这张图（本周唯一需要记住的"队形"）：

![环形 All-Reduce：梯度沿环流动求和](../../figures/out/w13d1_ring_allreduce.png)

所有进程排成一个**环**，每个进程只和左右两个邻居通信。核心技巧是把大张量**切成 $N$ 块**（$N$ = 进程数），分两个阶段让块沿环流动：

1. **第一阶段（求和归约）**：每块数据沿环转一圈，每经过一站就把当地的那份加进来。转完一圈，每块数据在**某一个**进程手里集齐了全体的和。
2. **第二阶段（分发）**：集齐的块继续沿环转一圈，沿途分发。转完后，**每个进程手里都有所有块的和**——拼起来就是完整的总梯度。

算一下通信量，体会它为什么优雅。设张量大小为 $M$：

- **天真方案**（都发给 0 号）：0 号要收 $(N-1) \times M$。64 张卡、28 GB 梯度，0 号要收 1.7 TB——原地爆炸。
- **环形方案**：每个进程每一步只发/收**一块**（大小 $M/N$），两个阶段各转 $N-1$ 步，每进程总收发量约为

$$
2 \times \frac{N-1}{N} \times M \approx 2M
$$

**每个进程大约只收发 2 份张量，而且和卡数 $N$ 基本无关**——64 张卡和 4 张卡，每个进程的通信负担几乎一样。卡越多，这个优势越碾压天真方案。

> 📌 **划重点：** all-reduce 的语义是"人人拿到和"；环形实现把它拆成"沿环求和 + 沿环分发"两圈，每进程通信量 $\approx 2M$、不随卡数膨胀。这就是它能扩展到几千张卡的原因。

> 📌 **AI 联系：** 环形 all-reduce 是 NCCL（NVIDIA 的 GPU 通信库）的主力算法之一，你今天训练的每一个大模型，梯度都是这样一圈一圈"转"出来的。真实实现还会用树形等更复杂的队形进一步压榨带宽，但"切小块、只和邻居传、通信量与 $N$ 无关"的思想完全一样。

---

## 2.3 `torch.distributed` 十分钟速成

PyTorch 把所有这些通信操作收在 `torch.distributed` 模块里（惯例缩写 `dist`）。用它只有两步：**先加入进程组，再调通信函数**。

**第一步：加入进程组。** 每个进程启动后都要"报到"，告诉队友们"我来了、我是几号、一共几个人"：

```python
dist.init_process_group(
    backend="gloo",                              # 通信后端：用哪个底层库传数据
    init_method="tcp://127.0.0.1:29500",         # 集合点：大家在哪个地址碰头
    rank=rank,                                   # 我是几号
    world_size=world_size,                       # 一共几个人
)
```

逐个讲：

- **`backend`**：通信后端，一句话区分——**gloo** 走普通网络协议、支持 CPU（本周用它，所以测试在 CPU 上就能跑）；**nccl** 是 NVIDIA 专为 GPU 写的，真实多卡训练用它，快得多。
- **`init_method`**：集合点地址。`tcp://127.0.0.1:29500` 的意思是"rank 0 会在这台机器的 29500 端口开一个'签到处'，其他进程都来这里碰头"。所有人报完到，进程组就算成立了。
- **`rank` / `world_size`**：第 1 章的词汇表——我的编号 / 总人数。

> 💡 **你可能会问：我在别的教程里见过 `MASTER_ADDR` / `MASTER_PORT` 环境变量，和这是一回事吗？**
>
> 是同一信息的另一种给法：不设 `init_method` 时，`torch.distributed` 会去读 `MASTER_ADDR`（集合点机器地址）和 `MASTER_PORT`（集合点端口）这两个环境变量——用 `torchrun` 启动分布式程序时它会自动帮你设好。我们的代码显式传 `init_method`，效果一样，更直观。

**第二步：调通信函数。** 报到之后，一行搞定 all-reduce：

```python
dist.all_reduce(tensor, op=dist.ReduceOp.SUM)   # 全体的张量按元素求和，结果写回 tensor
```

`op=dist.ReduceOp.SUM` 指定归约方式是"求和"（还有 `MAX`、`MIN` 等，训练梯度用 SUM）。**注意它是原地（in-place）操作**：`tensor` 的内容被直接改写成总和，不返回新张量。

> ⚠️ **易踩坑：** `all_reduce` 是**集体操作（collective）**——必须**所有**进程都调用它，操作才会完成。如果只有 rank 0 调了、rank 1 没调，rank 0 会**一直卡在这一行**等队友。分布式程序最常见的 bug 就是"某个进程少调/多调了一次集合操作"，症状是程序莫名挂死（hang），不是报错。

---

## 2.4 写代码：`init_process_group_gloo` 和 `all_reduce_sum`

本周前两个函数就是把上面两段话包成函数（参考答案）：

```python
def init_process_group_gloo(rank: int, world_size: int,
                            master_addr: str = "127.0.0.1", master_port: int = 29500):
    """加入进程组：每个进程用同一个地址端口、各自的 rank 报到。"""
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://{master_addr}:{master_port}",
        rank=rank,
        world_size=world_size,
    )


def all_reduce_sum(tensor: torch.Tensor) -> torch.Tensor:
    """把所有进程上这个张量的对应元素相加，每个进程都拿到和（原地修改）。"""
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return tensor
```

新面孔只有一个：`init_process_group_gloo` 的参数带**默认值**（`master_addr: str = "127.0.0.1"`）——调用时不传就用默认值，传了就覆盖（测试里会传一个随机端口，避免端口被占）。`all_reduce_sum` 里 `return tensor` 返回的是**被原地修改后的同一个张量**，只是图个调用方便。

---

## 2.5 测试在检查什么：两个进程，各出一个数

读 `tests/test_w13_distributed.py` 的第一个测试。先看"每个进程里跑的"worker 函数：

```python
def _worker_all_reduce(rank, world_size, port, impl_name, out_dir):
    mod = importlib.import_module(f"{impl_name}.distributed")   # 按 IMPL 加载 llmlab 或 reference
    mod.init_process_group_gloo(rank, world_size, master_port=port)
    t = torch.tensor([float(rank + 1)])     # rank 0 出 [1.0]，rank 1 出 [2.0]
    mod.all_reduce_sum(t)                   # all-reduce 后，两边都应变成 [3.0]
    torch.save(t, os.path.join(out_dir, f"rank{rank}.pt"))   # 把结果存进文件，留给裁判检查
    dist.destroy_process_group()            # 退群：释放进程组资源
```

再看"裁判"（测试本体）：

```python
def test_all_reduce_sum_two_processes(mod):
    impl = os.environ.get("IMPL", "llmlab")
    with tempfile.TemporaryDirectory() as d:
        mp.spawn(_worker_all_reduce, args=(2, _free_port(), impl, d), nprocs=2, join=True)
        t0 = torch.load(os.path.join(d, "rank0.pt"))
        t1 = torch.load(os.path.join(d, "rank1.pt"))
    assert torch.allclose(t0, torch.tensor([3.0]))  # 1 + 2
    assert torch.allclose(t1, torch.tensor([3.0]))
```

新面孔解释一下：

- **`mp.spawn(..., nprocs=2, join=True)`**：起 2 个新进程，每个进程执行 `_worker_all_reduce(rank, *args)`——`rank` 由 spawn 自动填入 0 和 1，`join=True` 表示"等两个进程都跑完再往下走"。它的完整工作原理（以及为什么 worker 必须写在模块顶层）是第 3 章的正文，这里先混个脸熟。
- **`_free_port()`**：找一个当前空闲的端口号当集合点，避免和别的程序撞车。
- **进程间怎么把结果交给裁判？** 靠**文件**：worker 把张量 `torch.save` 到临时目录，裁判等进程结束后 `torch.load` 回来检查。进程之间内存不通，文件系统是它们都能摸到的公共区域。

整个测试的画面：两个进程各出 `[1.0]` 和 `[2.0]`，all-reduce 之后**两边都必须是 `[3.0]`**——这正是"每个进程都拿到和"的语义验证。

现在轮到你了：实现 `llmlab/distributed.py` 里的 `init_process_group_gloo` 和 `all_reduce_sum`，然后：

```bash
make sync
bash scripts/gpu_pytest.sh w13
```

预期：`test_all_reduce_sum_two_processes` 变绿（`test_simple_ddp_averages_gradients` 还是红的，那是第 3 章的课表）。

> 📌 **划重点：** all-reduce = 人人拿到和；环形实现通信量 $\approx 2M$、与卡数无关。`torch.distributed` 两步走：`init_process_group` 报到（backend/init\_method/rank/world\_size 四件套），然后调集合操作。`all_reduce` 是原地修改的集体操作——所有进程都必须到场。

---

## 动手练习

1. 实现 `llmlab/distributed.py` 里的 `init_process_group_gloo` 和 `all_reduce_sum`，sync 后跑 `bash scripts/gpu_pytest.sh w13`，确认 `test_all_reduce_sum_two_processes` 变绿。
2. 思考题：`all_reduce` 是原地修改。如果某个场景下你**既要总和、又想保留自己那份本地张量**，该怎么办？
3. 纸笔题：4 个进程、梯度张量 100 MB。天真方案里 0 号要收多少数据？环形方案里每个进程大约收发多少？如果加到 64 个进程，两个数字分别怎么变？

## 参考答案

第 1 题实现见 `reference/distributed.py` 同名函数（卡住 20 分钟再看，看完合上书自己重写）。

第 2 题：先 `local = tensor.clone()` 复制一份再 `all_reduce(tensor)`——`clone` 出来的副本不参与通信，本地值就保住了。

第 3 题：天真方案 0 号收 $3 \times 100 = 300$ MB；环形方案每进程约 $2 \times \frac{3}{4} \times 100 = 150$ MB。加到 64 进程：天真方案 0 号要收 $63 \times 100 = 6.3$ GB（爆炸），环形方案每进程约 $2 \times \frac{63}{64} \times 100 \approx 197$ MB（几乎没变）——这就是"通信量与卡数无关"的威力。

---

梯度能加起来了。下一章把它用在刀刃上：`average_gradients` + `SimpleDDP`，拼出一个真的能训练的小 DDP，顺便把 `mp.spawn` 的多进程测试彻底讲透。

👉 **[第 3 章：手写 mini-DDP](./03-手写mini-DDP.md)**

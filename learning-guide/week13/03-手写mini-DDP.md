# 第 3 章：手写 mini-DDP

> 本章你将：
> - 实现 `average_gradients`：all-reduce 求和再除以 world\_size——数据并行的核心就这 3 行；
> - 用 `SimpleDDP` 把任意模型包成"分布式版"，并搞懂它和真实 PyTorch DDP 的差别；
> - 彻底看懂多进程测试：`mp.spawn` 怎么起进程、worker 为什么必须写在模块顶层、结果怎么靠文件传回来、测试怎么在本地复算"期望平均梯度"做对照；
> - 跑通 w13 全部测试。

---

## 3.1 `average_gradients`：求和之后，别忘了除

第 2 章的 `all_reduce_sum` 能把所有进程的张量加起来。但数据并行要的不是**和**，是**平均**：

$$
\bar{g} = \frac{g_0 + g_1 + \cdots + g_{N-1}}{N}
$$

第 1 章讲过为什么必须是平均：只有平均梯度才等于"整个大 batch 的梯度"，每个副本踩的步子才和单卡大 batch 训练一模一样。所以逻辑就两步：**先 all-reduce 求和，再除以 world\_size**——而且对模型里**每个参数的梯度**都要做一遍。参考答案（`reference/distributed.py`）：

```python
def average_gradients(model: nn.Module, world_size: int):
    """把每个参数的梯度在所有进程间求平均（数据并行的核心一步）。"""
    for p in model.parameters():
        if p.grad is not None:
            dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
            p.grad.div_(world_size)
```

逐行讲：

1. **`for p in model.parameters()`**：`model.parameters()` 你在 Week 2 就见过——它是"模型里所有可学习参数的迭代器"，`for` 循环逐个取出。不管模型有几层几个参数，这三行统统覆盖。
2. **`if p.grad is not None:`**：`p.grad` 是 `backward()` 之后挂在参数上的梯度张量。为什么要判空？因为没参与前向计算的参数（比如某些条件下被跳过的分支）`backward` 之后 `grad` 还是 `None`，对它 all-reduce 会报错。判一下是分布式代码的标准防御动作。
3. **`dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)`**：原地求和——这一行结束后，**每个进程**的 `p.grad` 都变成了全体梯度之和（第 2 章的语义，回忆"人人拿到和"）。
4. **`p.grad.div_(world_size)`**：`div` 是除法，**名字结尾的下划线表示"原地修改"**（Week 1 里 `add_` 的同款约定）——把 `p.grad` 里的每个元素直接除以 `world_size`，不造新张量。

四行合起来：求和、除人数，每个进程手里的梯度就变成了 $\bar{g}$。

> 💡 **你可能会问：为什么不直接让 all-reduce 求平均，非要先求和再除？**
>
> 两个原因。一是教学：拆成"求和 + 除法"两步，你能亲眼看到"平均 = 和 ÷ 人数"，没有黑盒；二是历史：gloo 后端长期不支持 `AVG` 这个归约操作（新版本才逐步加上），"SUM 再除"是到处都能跑的最稳妥写法。真实框架内部很多也是这么做的。

> ⚠️ **易踩坑：** 只 all-reduce 求和、**忘了除以 world\_size**，是数据并行最常见的 bug 之一。它**不报错**——只是梯度被放大了 $N$ 倍，等效于学习率偷偷乘了 $N$。8 卡训练时 loss 莫名起飞或震荡，先查这一行。

---

## 3.2 `SimpleDDP`：把"同步"包成一个壳

`average_gradients` 是个游离的函数，每次训练完一步都要记得手动调。更优雅的姿势是把它**包进模型里**——这就是 `SimpleDDP`：一个"壳"模块，把你的模型裹一层，对外提供"同步梯度"的按钮。参考答案全文（核心不到 20 行）：

```python
class SimpleDDP(nn.Module):
    """迷你 DistributedDataParallel：包一层你的模型，反向后调 sync_gradients() 同步梯度。"""

    def __init__(self, module: nn.Module):
        super().__init__()
        self.module = module
        self.world_size = dist.get_world_size() if dist.is_initialized() else 1

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)

    def sync_gradients(self):
        average_gradients(self.module, self.world_size)
```

新面孔有点多，逐个拆：

- **`class SimpleDDP(nn.Module)`**：壳本身也是个 `nn.Module`（Week 2 的"参数容器"），所以它能像普通模型一样被调用、被塞进优化器。`super().__init__()` 是固定动作：先让父类 `nn.Module` 完成初始化，自己的代码才能用它的机制。
- **`dist.is_initialized()`**：一句话——"进程组报到了吗？"调过 `init_process_group` 返回 `True`，否则 `False`。
- **`dist.get_world_size()`**：一句话——"问进程组：一共几个人？"返回第 1 章词汇表里的 world\_size。
- **`A if 条件 else B`**：Python 的条件表达式（三目运算），条件成立取 `A` 否则取 `B`。这行的意思是：**报到了就问人数，没报到就当他一个（world\_size = 1）**。这个设计很贴心：单进程调试时不用起进程组，`SimpleDDP` 照样能跑——`average_gradients` 除以 1，等于什么都没同步。
- **`forward(self, *args, **kwargs)`**：星号双星号是 Python 的"**参数转发**"语法——`*args` 把调用时收到的所有**位置参数**打包成一个元组，`**kwargs` 把所有**关键字参数**打包成一个字典；调用 `self.module(*args, **kwargs)` 时再原样"倒出来"传给里面的模型。效果：`ddp(X)` 完全等价于 `model(X)`，壳在前向上零存在感。

用法上，对比 Week 2 就背下来的训练五部曲，分布式版只多了一步：

| 步骤 | 单进程版 | SimpleDDP 版 |
|---|---|---|
| 1 | `optimizer.zero_grad()` | 一样 |
| 2 | `loss = model(X)` 前向 | `loss = ddp(X)` 前向（壳转发给里面的模型） |
| 3 | `loss.backward()` 反向 | 一样——各进程算出自己的本地梯度 |
| 4 | （无） | **`ddp.sync_gradients()`** ← 唯一新增：梯度平均 |
| 5 | `optimizer.step()` 更新 | 一样——但每个进程踩的都是同一份 $\bar{g}$ |

还记得本周开头那张图吗？现在你能把每个箭头对上代码了：

![数据并行（DDP）：各自算梯度，平均后同步更新](../../figures/out/w13d2_ddp.png)

"各自前向反向"就是第 2、3 步，"all-reduce 平均梯度"就是 `sync_gradients()`，"同步更新"是第 5 步——因为初始化相同（测试里用 `torch.manual_seed(0)` 保证）、每步梯度相同，两个副本永远一致。

> 📌 **AI 联系：** 真实的 PyTorch `DistributedDataParallel` 和 `SimpleDDP` 的思想一模一样，区别在工程：它给每个参数的梯度挂了 **hook**（钩子——"梯度一算好就自动叫我"的回调），反向传播还在算后面的层时，前面层已算好的梯度**已经开始传输**了——通信和计算**重叠（overlap）**，通信时间被藏起来。教学版用"显式调用 `sync_gradients()`"换来每一步都看得见，真实版用 hook 换来快。

> ⚠️ **易踩坑：** 忘了调 `sync_gradients()` 是 mini-DDP 最阴险的 bug——**不报错、不崩溃**，两个副本只是悄悄地各走各的：进程 0 吃全 1 的数据、进程 1 吃全 2 的数据，梯度不同、参数逐渐分叉，你以为在数据并行，其实是两个互不相干的单卡训练。分布式 bug 的第一定律：**它往往表现为"结果不对"，而不是"程序挂了"**。

---

## 3.3 多进程测试怎么跑：`mp.spawn` 逐行讲

本周的测试和你前 12 周见的都不一样：它不是"调你的函数、检查返回值"，而是**起两个真的进程**，让它们协作，再检查协作结果。这套玩法以后调任何分布式代码都用得上，值得彻底讲透。读 `tests/test_w13_distributed.py` 的第二个测试，先看 worker（每个进程里跑的那段）：

```python
def _worker_ddp(rank, world_size, port, impl_name, out_dir):
    mod = importlib.import_module(f"{impl_name}.distributed")
    mod.init_process_group_gloo(rank, world_size, master_port=port)
    torch.manual_seed(0)  # 两个进程同样的初始化
    model = nn.Linear(3, 1)
    ddp = mod.SimpleDDP(model)
    X = torch.full((2, 3), float(rank + 1))
    y = torch.ones(2, 1)
    loss = ((ddp(X) - y) ** 2).mean()
    loss.backward()
    ddp.sync_gradients()
    torch.save({"weight_grad": model.weight.grad, "bias_grad": model.bias.grad},
               os.path.join(out_dir, f"rank{rank}.pt"))
    dist.destroy_process_group()
```

注意这个 worker 的**数据设计很刁钻**：

- `torch.manual_seed(0)` 在**两个进程里都调了同一个种子**——所以两份 `nn.Linear(3, 1)` 的初始权重一模一样（第 1 章的"同一起跑线"）。
- `X = torch.full((2, 3), float(rank + 1))`：`torch.full(形状, 值)` 造一个"全都填同一个值"的张量——进程 0 的输入**全是 1**，进程 1 的**全是 2**。数据不同 → 本地梯度必然不同 → 如果同步后两个进程的梯度变得**一样**且**等于平均**，就证明同步真的发生了。要是两边数据一样，bug 版的"各算各的"也能蒙混过关，这个测试就白设计了。
- 最后把两份梯度 `torch.save` 进文件——第 2 章说过，进程间内存不通，**文件系统是它们和裁判之间的公共区域**。

再看裁判（测试本体）怎么把这两个进程"放"出来：

```python
def test_simple_ddp_averages_gradients(mod):
    impl = os.environ.get("IMPL", "llmlab")
    with tempfile.TemporaryDirectory() as d:
        mp.spawn(_worker_ddp, args=(2, _free_port(), impl, d), nprocs=2, join=True)
        g0 = torch.load(os.path.join(d, "rank0.pt"))
        g1 = torch.load(os.path.join(d, "rank1.pt"))
```

核心就一行 `mp.spawn`，逐参数讲：

- **`_worker_ddp`**：每个新进程要执行的函数。
- **`args=(2, _free_port(), impl, d)`**：除了 `rank` 之外的参数打包成元组——world\_size 是 2、一个空闲端口、实现名（llmlab 或 reference）、输出目录。
- **`nprocs=2`**：起 2 个全新进程。每个进程执行 `_worker_ddp(rank, *args)`，其中 **`rank` 由 spawn 自动填入 0 和 1**——这就是为什么 worker 的第一个参数必须是 rank。
- **`join=True`**：裁判在这行**等两个进程都跑完**再往下走。没有它，裁判会在 worker 还没存完文件时就去 `torch.load`，读到空气。

> ⚠️ **易踩坑：worker 必须写在模块顶层，不能写在测试函数里面。**
>
> 这是 `mp.spawn` 最著名的坑。原因：spawn 起的新进程是一张"白纸"（全新的 Python 解释器），它怎么知道要跑哪个函数？靠 **pickle**——Python 的对象序列化机制。裁判进程把"要跑 `_worker_ddp`"这件事 pickle 成一个包裹递给新进程，而 pickle 对函数**只记名字**（存的是"`tests.test_w13_distributed` 模块里叫 `_worker_ddp` 的那个函数"）；新进程拆包裹时**重新 import 这个模块、按名字找函数**。写在某个函数内部的局部函数没有"模块里的名字"可记，pickle 直接报 `Can't pickle ... attribute lookup failed`。所以你以后写分布式代码，记住这条铁律：**给 spawn 的函数，永远定义在文件顶层。**

至于"两个进程怎么找到彼此"——第 2 章讲过：worker 里的 `init_process_group_gloo` 用 `init_method=f"tcp://127.0.0.1:{port}"` 显式指定集合点；真实集群里更常见的给法是设 `MASTER_ADDR` / `MASTER_PORT` 环境变量（`torchrun` 会自动帮你设）。同一信息，两种给法，本周用前者。

---

## 3.4 裁判怎么判：在本地复算"期望平均梯度"

测试的后半段是最值得学的一招。裁判怎么知道"正确的平均梯度"是多少？它**在单进程里把两个进程该干的事自己模拟了一遍**：

```python
    # 在本地复算期望的"平均梯度"
    torch.manual_seed(0)
    model = nn.Linear(3, 1)
    grads = []
    for r in (1.0, 2.0):
        model.zero_grad()
        X = torch.full((2, 3), r)
        loss = ((model(X) - torch.ones(2, 1)) ** 2).mean()
        loss.backward()
        grads.append((model.weight.grad.clone(), model.bias.grad.clone()))
    expected_w = (grads[0][0] + grads[1][0]) / 2
    expected_b = (grads[0][1] + grads[1][1]) / 2
    # 两个进程上同步后的梯度都应等于平均梯度
    for g in (g0, g1):
        assert torch.allclose(g["weight_grad"], expected_w, atol=1e-6)
        assert torch.allclose(g["bias_grad"], expected_b, atol=1e-6)
```

读法：

1. **同一个种子、同一个模型**：`torch.manual_seed(0)` + `nn.Linear(3, 1)`，和 worker 里分毫不差——所以裁判手里的模型和两个进程的副本初始化完全相同。
2. **依次扮演两个进程**：`for r in (1.0, 2.0)` ——第一轮喂全 1 的 `X`（扮演 rank 0），第二轮喂全 2 的（扮演 rank 1），各自 `backward` 算出"本地梯度"，存进 `grads` 列表。每轮开头 `model.zero_grad()`（Week 2 的肌肉记忆：梯度默认累加，算新一轮前先清零）。
3. **`.clone()` 是细节也是坑**：`clone` 复制一份张量。不复制会怎样？`backward` 是把梯度累加进**同一个** `.grad` 张量对象——第二轮算完，你第一轮存的那个引用指向的内容已经被覆盖了。`clone` 把"当时的快照"留下来。
4. **算期望、下判决**：`expected = (g_rank0 + g_rank1) / 2` 就是理论上的平均梯度；然后检查**两个进程存回来的梯度都等于它**。`torch.allclose(a, b, atol=1e-6)` 是"逐元素近似相等"，`atol` 是允许的绝对误差（浮点运算有舍入，不能用 `==` 比小数）。

这最后一重检查非常严格：它不只检查"两个进程梯度相同"（一致性），还检查"相同得对"（正确性）。哪怕你的 `average_gradients` 忘了除 world\_size，"两个进程相同"依然成立，但数值是期望值的 2 倍——本地复算立刻把它揪出来。

> 📌 **划重点：** 分布式测试的四步套路——**spawn 起多进程 → 各进程把结果存文件 → 裁判读回文件 → 单进程复算期望值做对照**。worker 写模块顶层（pickle 只记名字）、集合点用 `init_method=tcp` 或 `MASTER_ADDR/PORT`、比较浮点用 `allclose`。这套组合拳以后调任何多进程 bug 都是你的第一套工具。

---

## 3.5 轮到你了：跑通 w13 全部测试

打开 `llmlab/distributed.py`，把 `average_gradients` 和 `SimpleDDP` 的三个方法实现掉（`init_process_group_gloo` 和 `all_reduce_sum` 第 2 章已经做完），然后：

```bash
make sync
bash scripts/gpu_pytest.sh w13
```

预期输出：2 个测试全绿——`test_all_reduce_sum_two_processes`（第 2 章成果）和 `test_simple_ddp_averages_gradients`（本章成果）。全绿的那一刻，你手里就有一个真的能跨进程训练的小 DDP 了。

> 📌 **划重点：** `average_gradients` = 遍历参数 → all-reduce SUM → `div_(world_size)`。`SimpleDDP` 是个 `nn.Module` 壳：`forward` 用 `*args/**kwargs` 原样转发，`sync_gradients()` 在 `backward` 之后、`step` 之前显式调用。真实 DDP 用 hook 自动同步并与计算重叠，思想一样，工程更快。

---

## 动手练习

1. 实现 `llmlab/distributed.py` 里的 `average_gradients` 和 `SimpleDDP`（`__init__` / `forward` / `sync_gradients`），sync 后跑 `bash scripts/gpu_pytest.sh w13`，确认 2 个测试全绿。
2. 思考题：worker 里如果删掉 `ddp.sync_gradients()` 这一行，测试会怎么挂？两个 rank 存下来的梯度分别等于什么？（提示：对照 3.4 节裁判复算的那两份本地梯度。）
3. 思考题：把测试改成 4 个进程（`nprocs=4`），worker 里 `X` 仍然填 `rank + 1`（也就是全 1、全 2、全 3、全 4）。3.4 节"本地复算"那段代码要改哪几处？

## 参考答案

第 1 题的实现见 `reference/distributed.py` 同名函数和类（卡住 20 分钟再看，看完合上书自己重写）。

第 2 题：`test_simple_ddp_averages_gradients` 会挂在最后的 `allclose` 断言上。删掉同步后，rank 0 存的梯度等于裁判算出的 `grads[0]`（全 1 数据的本地梯度），rank 1 存的等于 `grads[1]`——两者都**不等于**平均值 `expected`，断言失败。这正是 3.2 节那个"易踩坑"：不报错，只是结果不对。

第 3 题：改两处。① 循环从 `for r in (1.0, 2.0)` 变成 `for r in (1.0, 2.0, 3.0, 4.0)`（扮演 4 个进程）；② 期望值从两份平均变成四份平均：`expected_w = (grads[0][0] + grads[1][0] + grads[2][0] + grads[3][0]) / 4`，bias 同理。

---

数据并行到此完整收官：副本、切数据、平均梯度、同步更新。但第 1 章留了个尾巴——"存不下"的问题数据并行管不了（每个副本都要存完整模型）。下一章是概念导览：当模型大到一份参数都塞不进一张卡时，工业界的三板斧——FSDP、张量并行、流水线并行。

👉 **[第 4 章：大模型时代的并行策略](./04-大模型时代的并行策略.md)**

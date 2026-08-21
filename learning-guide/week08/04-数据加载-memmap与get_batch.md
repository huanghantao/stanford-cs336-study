# 第 4 章：数据加载——memmap 与 get_batch

> 本章你将：
> - 走完数据管道的最后一棒：文本 → token id → `.npy` 文件 → 训练时的随机批次；
> - 认识 `np.memmap`：为什么 2GB 的语料**不用读进内存**也能像数组一样切片；
> - 彻底搞懂语言模型的标签从哪来：**x 与 y 错一位**，y 就是 x 往左挪一格；
> - 亲手写出 `get_batch`，并用"可复现的随机"（generator）通过测试。

---

## 4.1 先看全景：数据管道全览

从一本小说到模型嘴里的一口饭，整条管道是这样的（纯文本示意）：

```text
TinyStories.txt ──(Week 4 的 Tokenizer)──► token id 序列
      ──(scripts/encode_corpus.py)──► tokens.npy（一维整数数组，落盘）
      ──(np.memmap)──► 按需读盘，不切不进内存
      ──(get_batch)──► (x, y) 两个 (batch, context) 张量，送上 GPU
```

前两个环节你已经有了：Week 4 训练的分词器负责"文本 ↔ token id"。`scripts/encode_corpus.py` 是个一次性的离线脚本，把整份语料编码好存成 `.npy`：

```bash
python scripts/encode_corpus.py \
    --tokenizer data/tokenizer_tinystories.pkl \
    --input data/TinyStoriesV2-GPT4-train.txt \
    --out data/tinystories_train_tokens.npy
```

打开它看一眼，核心就三行：读入文本 → `tok.encode(chunk)` 分块编码（20 万字符一块，顺便打进度）→ `np.array(all_ids, dtype=np.uint16)` 存盘。`uint16` 是"0 到 65535 的无符号整数"，一个词表 5 万以内的 id 用 2 个字节就够了——比 int64 省 4 倍磁盘和内存，是存 token 流的惯例。

本章的主角是后两个环节：**怎么读这个文件**（memmap），以及**怎么从里面挖出一口一口的训练批次**（get_batch）。

---

## 4.2 memmap：不把 2GB 读进内存

TinyStories 全量编码后大约 5 亿个 token，uint16 存下来约 1GB；真实语料（比如 OpenWebText）是几十 GB。**直接 `np.load` 读进内存？Mac 的内存先爆给你看。**

`np.memmap`（memory map，内存映射）的解法很优雅：**不把文件读进来，而是让操作系统把文件"假装"成一块内存**。你拿到的对象用起来和普通 numpy 数组一模一样（能 `len()`、能切片 `data[s:s+64]`），但背后什么都没加载——只有当你真的切了某一段，操作系统才把**那一小段**从磁盘读上来。

```python
import numpy as np

data = np.load("tokens.npy", mmap_mode="r")   # mmap_mode="r"：只读的 memmap
print(len(data))        # 500000000——立即返回，没读盘
print(data[100:110])    # 只把这一小段读上来
```

`np.load(..., mmap_mode="r")` 返回的就是 memmap 对象（`"r"` = read only，只读）。第 5 章的 `train_lm.py` 里加载数据用的正是这一行。

> 💡 **你可能会问：每次切片都读盘，会不会很慢？**
>
> 操作系统比你想象的聪明：它按"页"（通常 4KB）读，还会把最近读过的页缓存起来。训练时每个 step 只切 `batch_size × context_length` 个数字（比如 32 × 64 = 2048 个，4KB 而已），对磁盘来说是毛毛雨。真正昂贵的计算在 GPU 上，数据管道完全跟得上——Week 10 学性能剖析时你可以亲自验证这一点。

---

## 4.3 x 与 y 错一位：标签不用标，原文自带

监督学习需要"输入 + 标准答案"。语言模型的妙处是：**语料本身就是答案**。给模型一段 token 序列，它在位置 $t$ 的任务是预测第 $t+1$ 个 token——而第 $t+1$ 个 token 就在原文里写着呢。

所以从一个长度为 `context_length` 的窗口里，能同时切出输入和目标：

```text
原文片段：  [ the,  cat,  sat,  on,  the,  mat ]
x（输入）:  [ the,  cat,  sat,  on,  the ]       ← data[s   : s+T  ]
y（目标）:  [ cat,  sat,  on,   the, mat ]       ← data[s+1 : s+T+1]
```

**y 就是 x 整体往左挪一格**（或者说：x 的第 $t$ 个位置，标签是第 $t+1$ 个 token）。一个窗口 $T$ 个 token，产出 $T$ 道"预测下一个"的题——数据利用率拉满，一个 token 都不浪费。配合 Week 6 的因果掩码（每个位置不许偷看未来），一次前向就把 $T$ 道题全考了。

> ⚠️ **易踩坑：** 切片的起点不同，**长度相同**：x 是 `data[s : s+T]`，y 是 `data[s+1 : s+T+1]`，都是 $T$ 个元素。新手常写成 y 比 x 长一截，或者干脆 y = x（模型直接背答案，loss 秒降到 0 但啥也没学会）。测试里有专门的断言抓这两类错（4.5 节细读）。

---

## 4.4 写 `get_batch`：随机挖窗口

思路三句话：随机抽 `batch_size` 个起点 → 每个起点切出 x 段和 y 段 → 堆成张量送上设备。参考答案：

```python
def get_batch(data: np.ndarray, batch_size: int, context_length: int,
              device: str = "cpu", generator: torch.Generator | None = None):
    """从一维 token 流里随机挖 batch_size 段，返回 (输入, 目标)：目标是输入右移一位。"""
    n = len(data)
    starts = torch.randint(0, n - context_length, (batch_size,), generator=generator)
    x = torch.stack([torch.as_tensor(np.asarray(data[s:s + context_length]), dtype=torch.long)
                     for s in starts.tolist()])
    y = torch.stack([torch.as_tensor(np.asarray(data[s + 1:s + context_length + 1]), dtype=torch.long)
                     for s in starts.tolist()])
    return x.to(device), y.to(device)
```

逐行讲（设 $T$ = context_length）：

1. **`torch.randint(0, n - T, (batch_size,), generator=generator)`**：在 $[0, n - T)$ 区间里随机抽 `batch_size` 个整数当起点。上界是 $n - T$ 而不是 $n$——保证 $s + T$ 不越界（其实 y 要读到 $s + T$，上界 $n - T$ 恰好让 y 的最后一格是 $n-1$，刚好顶住数组尾，完美）。`(batch_size,)` 是"要几个"的形状。`generator` 见下面第 4 点。
2. **`data[s : s+T]` / `data[s+1 : s+T+1]`**：上一节的"错一位"切片。`data` 是 memmap 时，这两行就是"按需读盘"发生的地方。
3. **`np.asarray(...)`**：memmap 的切片是个"视图"，`np.asarray` 把它落实成普通 numpy 数组，torch 转换时不会有兼容问题。
4. **`torch.as_tensor(..., dtype=torch.long)`**：numpy 数组 → torch 张量。必须 `dtype=torch.long`：memmap 里是 uint16，而 Week 5 的 Embedding 查表要求索引是整数（long = int64）——dtype 不对，Embedding 直接报错。
5. **列表推导 + `torch.stack`**：`[... for s in starts.tolist()]` 对每个起点各造一个长度为 $T$ 的一维张量，`torch.stack` 把它们**叠成二维**——$B$ 个 `(T,)` 叠成 `(B, T)`。（`stack` 和 Week 1 见过的 `torch.cat` 不同：stack 会**新开一维**来叠，cat 是在已有维度上拼接。）`starts.tolist()` 把张量变回 Python 整数列表，方便循环。
6. **`.to(device)`**：把 `(B, T)` 张量搬上 GPU（`device="cuda"` 时）。Week 1 第 5 章的老功夫——模型在哪，数据就得搬到哪。

**`generator` 参数是干嘛的？** `torch.Generator` 是 torch 的"独立随机数发生器"——一句话解释：自己带一个种子，**和全局随机状态互不干扰**。测试要复现"随机抽批次"，就造一个固定种子的 generator 传进来；训练脚本也用它（第 5 章），这样数据抽样的随机性和模型初始化的随机性各管各的，改一边不影响另一边。

```python
g = torch.Generator().manual_seed(7)   # 种子 7 的独立发生器
```

---

## 4.5 测试讲读：错一位 + 可复现

`test_get_batch_shapes_and_shift` 用 `np.arange(1000)`（0 到 999 的数组）当假数据——数据本身有规律，"错一位"就能精确验证：

```python
x, y = tr.get_batch(data, batch_size=8, context_length=16, generator=g)
assert x.shape == (8, 16) and y.shape == (8, 16)
assert x.dtype == torch.long and y.dtype == torch.long
for i in range(8):
    assert torch.equal(y[i], x[i] + 1)        # arange 数据：下一个数 = 这个数 + 1
    assert torch.equal(y[i][:-1], x[i][1:])   # y 去掉尾巴 = x 去掉头
```

三条性质层层递进：

1. **形状和 dtype**：`(8, 16)`、long——Embedding 的硬性要求；
2. **`y[i] == x[i] + 1`**：因为假数据是连续整数，"下一个 token"恰好是"当前值 + 1"，错一位变成了可断言的等式；
3. **`y[i][:-1] == x[i][1:]`**：同一个性质的另一种写法——y 去掉最后一个元素，应该和 x 去掉第一个元素完全重合（两个窗口重叠的部分）。切片语法 `[:-1]`（从头到倒数第二）和 `[1:]`（从第二到尾），不熟的话现在记一下，后面天天用。

第二组测试 `test_get_batch_deterministic_with_generator` 验收 generator 的意义：两个**同种子**的 generator 各抽一次，结果必须逐位相同——"随机但可复现"，调试和写论文都靠它。

> 📌 **AI 联系：** 真实 LLM 训练的数据管道比本章多两层（多文件拼接、多进程预取、按文档边界对齐），但内核就是这三行：memmap 大文件、随机起点、"错一位"造标签。你在 nanoGPT 的 `get_batch` 里会看到几乎一样的代码——那个函数正是以 CS336 的这个写法为原型广为人知的。

> 📌 **划重点：** 语料离线编码成 uint16 的 `.npy`；`np.memmap` 让 2GB 文件"用到哪段读哪段"；y = x 左移一格（`data[s+1 : s+T+1]`）；随机起点用独立 generator 保证可复现。

---

## 动手练习

1. 实现 `llmlab/training.py` 的 `get_batch`，sync 后跑 `bash scripts/gpu_pytest.sh w08`，确认 `test_get_batch_shapes_and_shift` 和 `test_get_batch_deterministic_with_generator` 两个测试变绿。
2. 思考题：`torch.randint` 的上界写的是 `n - context_length` 而不是 `n - context_length - 1`。y 切片要读到 `data[s + context_length]`（即第 $s+T$ 个元素），为什么这个上界恰好安全？（提示：`randint` 的上界是**开区间**，取不到上界本身。）
3. 思考题：如果不传 `generator`（用全局随机数），`test_get_batch_deterministic_with_generator` 还能过吗？为什么训练脚本里也坚持自己造一个 generator，而不是直接用全局的？

## 参考答案

第 1 题实现见 `reference/training.py` 的 `get_batch`（卡住 20 分钟再看）。

第 2 题：`randint(0, n - T, ...)` 抽到的最大起点是 $s = n - T - 1$（上界开区间）。此时 y 切片是 `data[n-T : n]`，最后一个元素是 `data[n-1]`——正好是数组的最后一个元素，不越界。所以 `n - T` 是"恰好顶住尾部"的最优上界：再大 1 会越界，再小 1 则浪费掉数组末尾那一段当窗口的机会。

第 3 题：不能过——全局随机状态会被其他代码（比如模型初始化的 `torch.randn`）消耗，两次调用之间状态变了，抽样结果就不同。训练脚本用独立 generator，是为了让"数据抽样顺序"只由数据种子决定：改模型初始化的种子、或在训练前多做几次随机操作，都不会改变数据流——实验对比才干净。

---

燃料管道通了。最后一章收个大尾：把训练进度**存档**（断点续训的保险），然后通读 `scripts/train_lm.py`——看 Week 5–8 的全部零件如何组装成一台真能跑的训练机器。

👉 **[第 5 章：训练循环与存档](./05-训练循环与存档.md)**

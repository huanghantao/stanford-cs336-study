# 第 4 章：动手实战——玩具版 BPE

> 本章你将：
> - 把第 1、3 章的零件组装成 `train_bpe_toy`：一个完整的（玩具版）BPE 训练器；
> - 学会字典推导式 `{i: bytes([i]) for i in range(256)}` 这个造初始词表的经典句式；
> - 跑通本周全部 8 个测试，并在自己选的句子上训练、观察合并顺序；
> - 回答一个关键问题：玩具版为什么在真实语料上慢到不可用？（这就是 Week 4 的预告）

---

## 4.1 先看全局：`train_bpe_toy` 的骨架

第 3 章我们手算了三轮循环：统计 → 选冠军 → 合并 → 再统计……现在把这个循环写成函数。参考答案（`reference/bpe.py`）一共 14 行：

```python
def train_bpe_toy(text: str, num_merges: int):
    """玩具版 BPE：直接在整段文本的字节序列上合并 num_merges 次。

    返回 (vocab, merges)：vocab 是 {id: bytes}，merges 是 [(bytes, bytes), ...]（按合并顺序）。
    """
    vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
    merges: list[tuple[bytes, bytes]] = []
    ids = text_to_bytes(text)
    next_id = 256
    for _ in range(num_merges):
        counts = count_pairs(ids)
        if not counts:
            break
        pair = most_frequent_pair(counts)
        ids = merge(ids, pair, next_id)
        vocab[next_id] = vocab[pair[0]] + vocab[pair[1]]
        merges.append((vocab[pair[0]], vocab[pair[1]]))
        next_id += 1
    return vocab, merges
```

先建立地图。函数做四件事：

1. **初始化**：词表 = 256 个单字节；合并规则表 = 空；序列 = 文本的字节 id。
2. **循环 `num_merges` 次**：每轮走三件套，造出一个新 token。
3. **记账**：新 token 的编号进 `vocab`、合并的双方进 `merges`。
4. **返回** `(vocab, merges)`——**词表 + 合并规则，这就是一个分词器的全部家当**。

下面分块精读。

---

## 4.2 初始化三行：词表、规则表、字节序列

```python
vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
merges: list[tuple[bytes, bytes]] = []
ids = text_to_bytes(text)
next_id = 256
```

**第一行**是本周最后一个 Python 新句式：**字典推导式**。`{i: bytes([i]) for i in range(256)}` 读作"对 `range(256)` 里的每个 `i`，在字典里放一条 `i: bytes([i])`"。等价于：

```python
vocab = {}
for i in range(256):
    vocab[i] = bytes([i])
```

其中 `bytes([i])` 是第 1 章见过的操作：从"整数列表"造 `bytes` 对象。`i = 97` 时 `bytes([97]) == b"a"`。所以这一行造出的就是**初始词表：id 0~255，每个 id 对应一个单字节**——第 1、2 章反复铺垫的"256 个字节是起点"，落地就是这一行。

**第二行**：`merges` 是空列表，准备按顺序记录每次合并。注意类型标注写的是 `list[tuple[bytes, bytes]]`——再次提醒第 3 章的约定：**merges 里存的是字节对，不是 id 对**。

**第三、四行**：`ids` 是待压缩的字节序列（用你第 1 章写的 `text_to_bytes`）；`next_id` 是下一个要发放的新编号，从 256 起。

---

## 4.3 循环体：每轮三件套 + 两行记账

```python
for _ in range(num_merges):
    counts = count_pairs(ids)
    if not counts:
        break
    pair = most_frequent_pair(counts)
    ids = merge(ids, pair, next_id)
    vocab[next_id] = vocab[pair[0]] + vocab[pair[1]]
    merges.append((vocab[pair[0]], vocab[pair[1]]))
    next_id += 1
```

逐行讲：

1. **`for _ in range(num_merges)`**：循环 `num_merges` 次。变量名写成下划线 `_` 是 Python 的约定："这个计数我用不上"——循环体里确实没有用到第几轮这个数字。
2. **`counts = count_pairs(ids)`**：统计当前序列的相邻对（第 3 章你写的函数）。
3. **`if not counts: break`**：空字典在 Python 里是"假"，`not counts` 就是"counts 是空的"。什么时候会空？序列只剩 0 或 1 个元素时（第 3 章测试验证过）——没什么可合了，提前收工（`break` 跳出循环）。不写这句，下一轮 `most_frequent_pair` 对空字典调 `max` 会直接报错。
4. **`pair = most_frequent_pair(counts)`**：选冠军（含"并列取字典序更大"的规则）。
5. **`ids = merge(ids, pair, next_id)`**：执行合并，序列换上新版本。
6. **`vocab[next_id] = vocab[pair[0]] + vocab[pair[1]]`**：记账第一笔。`pair[0]` 和 `pair[1]` 是冠军对的两个 id，`vocab[...]` 查出它们各自的字节内容；`bytes` 对象的 `+` 就是**拼接**（`b"a" + b"b" == b"ab"`）。拼出来的结果就是新 token 的字节内容，存进词表。
7. **`merges.append((vocab[pair[0]], vocab[pair[1]]))`**：记账第二笔，把"谁和谁合并的"按顺序记下来。第 4 周编码时会用到这个顺序（先合并的优先级高）。
8. **`next_id += 1`**：编号发出去一个，下一位。

> 💡 **你可能会问：第 6、7 行里为什么要在 merge 之后才查 `vocab[pair[0]]`？**
>
> 因为 `pair` 里的 id 对应的字节内容**早就存在词表里**了——要么是初始的单字节，要么是之前某轮合并造出来的（比如第 3 章手算的第 2 轮，`pair = (256, 256)`，查出来是 `b"ab"`）。合并只动 `ids` 序列，词表只增不改，所以任何时候查都查得到。

---

## 4.4 跑测试：8 个全绿

对照测试（`tests/test_w03_bpe_basics.py`）最后两条，看 `train_bpe_toy` 的验收标准：

```python
def test_train_bpe_toy_one_merge(mod):
    bpe = mod("bpe")
    vocab, merges = bpe.train_bpe_toy("abababab", 1)
    assert merges == [(b"a", b"b")]       # 合并记录：第 1 次是 a+b
    assert vocab[256] == b"ab"            # 新 token 256 的内容是 "ab"
    assert len(vocab) == 257              # 256 个初始 + 1 个新的

def test_train_bpe_toy_multi_merge(mod):
    bpe = mod("bpe")
    vocab, merges = bpe.train_bpe_toy("abababab", 2)
    assert merges[1] == (b"ab", b"ab")    # 第 2 次合并的是 ab+ab
    assert vocab[257] == b"abab"
```

正是第 3 章 3.6 节手算的前两轮——**你的手工模拟就是测试的标准答案**。这就是"先手算、再写码"的好处：实现对不对，你心里早有数。

实现完 `train_bpe_toy`，sync 并跑全套测试：

```bash
make sync
bash scripts/gpu_pytest.sh w03
```

预期输出（8 个全绿）：

```text
tests/test_w03_bpe_basics.py ........                      [100%]
8 passed
```

到这里，本周的战斗任务完成。但别合上电脑——下面的小实验才是理解的关键。

---

## 4.5 小实验：在自己选的句子上训练一个词表

本周代码是纯 Python，Mac 本地就能玩。在项目根目录开一个 Python：

```python
from reference.bpe import train_bpe_toy   # 先用参考答案玩；你的实现绿了之后换成 llmlab.bpe

text = "the cat sat on the mat. the cat ate the rat."
vocab, merges = train_bpe_toy(text, num_merges=10)

for i, (left, right) in enumerate(merges):
    print(f"第{i+1}次合并: {left} + {right} -> {left + right}")
```

观察输出，你会看到非常"有语言味道"的顺序——高频组合先被合出来，然后像滚雪球一样越滚越长：

```text
第1次合并: b'a' + b't' -> b'at'
第2次合并: b'e' + b' ' -> b'e '
第3次合并: b't' + b'h' -> b'th'
第4次合并: b'th' + b'e ' -> b'the '
第5次合并: b'at' + b' ' -> b'at '
第6次合并: b'the ' + b'c' -> b'the c'
第7次合并: b'the c' + b'at ' -> b'the cat '
...
```

慢着，仔细看第 2、4、7 次合并——`b'e '` 是字母 e **加一个空格**，`b'the cat '` 干脆跨过了单词之间的空格！这正是 4.6 节要说的"玩具版没有预分词、合并会跨过词边界"的活标本。先记住这个观察，本章结尾会收回来讲。

再试试这些玩法，每个都值得动手：

- **换中文**：`train_bpe_toy("好好学习，天天向上。好好学习，天天向上。", 10)`。注意合并的双方经常是 `b'\xe4' + b'\xbd'` 这种"半个汉字"的字节对——BPE 在字节层面工作，先拼回完整的汉字（3 个字节），再把常见词拼起来。
- **看词表内容**：`print(vocab[256], vocab[257], ...)`，把新 token 的字节 `.decode("utf-8")` 还原成文字看看（第 1 章的技能）。
- **加大 `num_merges`**：20、50、100，观察合并出来的片段越来越长、越来越像"词"，直到 `break` 提前收工（序列里没对可合了）。

> 📌 **AI 联系：** 你现在手里这个 14 行的函数，和 GPT-2 训练词表的算法是**同一个**。区别只在工程：GPT-2 在 40GB 文本上合并 50000 次，你在 40 个字符上合并 10 次。算法层面，一节课的差距；工程层面，就是下一节的思考题。

---

## 4.6 思考题：玩具版为什么在真实语料上慢到不可用？

`train_bpe_toy` 在几十个字节上飞快，但如果给它一部小说（比如 100 万字节），它会慢到让你怀疑人生。慢在哪？数一数每一轮的开销：

1. **每轮都要从头扫一遍整个序列**（`count_pairs` 是 $O(L)$），而每合掉一对，序列只变短一点点。合并 50000 次 ≈ 扫序列 50000 遍，总开销约 $O(L \times \text{合并次数})$。100 万字节 × 50000 轮 = 500 亿次操作。
2. **`merge` 也要扫整个序列**，同样的问题。
3. 还有重复的浪费：整段文本里同样的词（比如 `the`）出现了几万次，每一轮都在每个 `the` 上重复统计同样的对——**同样的工作做了几万遍**。
4. 另外还有个正确性问题（不只是慢）：直接把整段文本当一条序列，合并会**跨过词的边界**——`"cat sat"` 里的 `t s` 也可能被合成一个 token，而这种跨词片段毫无意义。真实分词器会先把文本切成"词"，只在词内合并。

**下周（Week 4）的完整版 `train_bpe` 会一次性解决这三个问题**：用 GPT-2 的正则先做预分词（解决跨边界）；用词频表让重复的 `the` 只存一份（解决重复劳动）；再维护"相邻对 → 包含它的词"的索引，每次合并**只更新受影响的词**，不再整序列重扫（解决重复扫描）。到时候你会回头看这个玩具版，就像 Week 2 回头看 matrix-intuition 的 numpy 网络一样亲切。

> ⚠️ **易踩坑：** 玩实验时如果用 `llmlab.bpe` 而某个函数还没实现，报错会是 `NotImplementedError: TODO: ...`——这不是你的实验代码错了，是战场还没填完。跑绿 `bash scripts/gpu_pytest.sh w03` 后再换过来。

> 📌 **划重点：** `train_bpe_toy` = 初始词表（256 字节，字典推导式）+ 循环三件套 + 两行记账（`vocab[next_id]` 存拼接字节、`merges` 按顺序存字节对）。返回的 `(vocab, merges)` 就是分词器的全部资产。它慢在每轮全序列重扫、重复词重复算——Week 4 用预分词 + 词频表 + 增量更新解决。

---

## 动手练习

1. 实现 `llmlab/bpe.py` 里的 `train_bpe_toy`（可以调你已经写好的四个函数），跑 `bash scripts/gpu_pytest.sh w03` 到 **8 个全绿**。
2. 本地实验：用你自己的实现（或参考答案）在 `"low low lower lowest"` 上训练 8 次合并，打印每次合并的内容。对照第 3 章那张 "lowest" 图，说说哪些合并在预料之中、哪些让你意外。
3. 思考题：如果语料是 `"aaaaaa"`（6 个 a），`train_bpe_toy(text, 10)` 会合并几次就提前 `break`？词表里最终多了几个条目？（提示：注意 `merge` 的不重叠规则和每轮序列长度怎么变。）

## 参考答案

第 1 题实现见 `reference/bpe.py` 的 `train_bpe_toy`（卡住 20 分钟再看；看完建议把自己版本删掉重写一遍，这个函数值得默写）。

第 2 题：实际合并顺序是 `o+w → ow`、`l+ow → low`、`_+low → _low`（`_` 表示空格）、`_low+e → _lowe`、`_lowe+s → _lowes`、`_lowes+t → _lowest`、`_lowe+r → _lower`、`_lower+_lowest → _lower _lowest`。可能让你意外的有两点：一是空格也参与合并（`_low` 带着前导空格成了 token）——因为玩具版没有预分词；二是第 8 次合并把 `_lower` 和 `_lowest` 两个**词**粘成了一整个 token，这正是"跨词边界合并"的极端例子，Week 4 的预分词就是来治它的。对照 "lowest" 那张图：图里假设词表已经有了 `lo`、`es` 这些条目，是"编码"视角；你这里是"训练"视角，两者是同一套合并规则的两种用法。

第 3 题：合并 3 次就 `break`，词表多 3 个条目。推演：`[a,a,a,a,a,a]` → 第 1 轮 `(a,a)` 出现 5 次，不重叠合并后 `[256,256,256]`（3 个）；第 2 轮 `(256,256)` 出现 2 次，合并后 `[257,256]`（2 个）；第 3 轮序列是 `[257,256]`，相邻对 `(257,256)` 出现 1 次，合并后 `[258]`（1 个）；第 4 轮 `count_pairs([258])` 返回空字典，`break`。每轮长度 6 → 3 → 2 → 1。

---

本周收官：文本 → 字节 → 合并 → 词表，全链路你已经亲手走通。下周给这个玩具装上"预分词"和"增量更新"两台发动机，做出能在真实语料上训练、能真正 encode/decode 的**完整 BPE 分词器**。

👉 **[Week 4：手写 BPE 分词器](../week04/README.md)**

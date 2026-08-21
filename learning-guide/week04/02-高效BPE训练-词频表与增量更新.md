# 第 2 章：高效 BPE 训练——词频表与增量更新

> 本章你将：
> - 算一笔账，看清玩具版 BPE 在真实语料上为什么慢到不可用；
> - 理解三个数据结构——`word_freq`、`pair_count`、`pair_words`——各自解决什么问题；
> - 拿下全书最难的代码之一：**增量更新**（合并一对，只动受影响的词，不重扫全语料）；
> - 写出完整的 `train_bpe`。

---

## 2.1 先算账：玩具版慢在哪

Week 3 的玩具版每合并一次，就做两件事：`count_pairs` 把**整条字节序列**从头扫一遍，然后 `merge` 再扫一遍做替换。语料只有一句话时毫无感觉，现在把数字换成真实规模：

- 语料：TinyStories 取前 500 万个字符，字节序列长度约 $N = 5 \times 10^6$；
- 目标词表 2000，意味着要约 $1750$ 轮合并（256 个初始字节 + 1744 个新 token）；
- 每轮扫两遍整条序列：总扫描量约 $1750 \times 2 \times 5 \times 10^6 \approx 1.8 \times 10^{10}$ 次操作。

一百多亿次操作，Python 的 speed 大概是每秒几千万次——**几个小时起步**。更要命的是，这几个小时里 99% 的工作是白干的：

> 📌 **划重点（关键洞察）：** 每合并一对（比如把 `e` `r` 合成 `er`），**全语料里只有包含 `er` 这个词的片段受到了影响**。其他词的相邻对统计一个字都没变——可玩具版每次都把它们全部重新数了一遍。

本章的全部内容，就是把这句直觉变成代码：**合并之后，只更新"受影响的词"的账目**，这叫**增量更新（incremental update）**。这也是 CS336 A1 官方作业对 BPE 训练的核心要求。

---

## 2.2 三个数据结构：各自的"为什么"

直接上代码会把你看晕，我们反过来：逐个问"没有它会怎样"，三个数据结构就顺理成章了。

### 数据结构一：`word_freq` —— 词频表（相同的词只存一份）

**问题：** 500 万字符的语料，" the" 这种词要出现几万次。难道在内存里存几万个 `" the"`？

**答案：** 当然不。把相同的词合并成一条记录：**词 → 出现次数**。

```python
word_freq: dict[tuple[bytes, ...], int] = {}
# 例：{ (b'l', b'o', b'w'): 5,  (b' ', b'n', b'e', b'w', b'e', b'r'): 6, ... }
```

两个细节要解释（都是 Python 生疏的读者会卡住的点）：

1. **key 为什么是字节元组 `(b'l', b'o', b'w') 而不是字符串 `"low"`？** 因为 BPE 的合并是在**字节层面**进行的，合并到一半可能出现"半个 UTF-8 字符"（比如"你"的 3 个字节只合了前 2 个）——这种字节串根本不是合法文字，Python 字符串存不下它，`bytes` 才行。`b'l'` 就是"字节版的字母 l"。
2. **为什么是元组（tuple）不是列表（list）？** 因为 Python 字典的 key 必须**不可变**。列表可以随时 append（会变），不能当 key；元组造出来就定死了，可以当 key。记住口诀：**"会变的不能当钥匙"**。

有了它，"统计相邻对"的扫描量从"整条语料的长度"骤降到"不同词的数量 × 词长"——通常小几个数量级。

### 数据结构二：`pair_count` —— 每个相邻对在全语料出现几次

**问题：** 每轮要选"最频繁的一对"，难道每轮都从 `word_freq` 重新统计？

**答案：** 维护一张**全局对频表**，合并后只做局部修改（2.4 节的主角）：

```python
pair_count: dict[tuple[bytes, bytes], int] = {}
# 例：{ (b'e', b'r'): 9,  (b'n', b'e'): 8, ... }
```

注意计数规则：某对在某个词里出现了几次，要**乘上这个词的频率**再累加。比如 `" newer"` 频率 6，它里面的 `(e, r)` 对全语料的贡献就是 6。建表代码：

```python
for word, freq in word_freq.items():
    for i in range(len(word) - 1):
        pair = (word[i], word[i + 1])
        pair_count[pair] = pair_count.get(pair, 0) + freq
```

`pair_count.get(pair, 0)` 的意思是"查出 pair 当前的计数，查不到就当 0"——第一次遇到某对时不会报错。这个 `dict.get` 套路本周要用几十次。

### 数据结构三：`pair_words` —— 每个相邻对出现在哪些词里

**问题：** 增量更新时，怎么知道"哪些词受这次合并影响"？总不能每次合并都把 `word_freq` 翻一遍找——那不又回到重扫了吗？

**答案：** 再建一张**反向索引**：对 → 包含它的词的集合。

```python
pair_words: dict[tuple[bytes, bytes], set] = {}
# 例：{ (b'e', b'r'): { (b' ',b'n',b'e',b'w',b'e',b'r'), (b' ',b'w',b'i',b'd',b'e',b'r') }, ... }
```

这里第一次出现 **set（集合）**：一个**自动去重、查找飞快**的容器。`s.add(x)` 加元素（重复加也只有一个），`x in s` 查在不在，都是瞬间完成。把"词装进 set"用一行 `pair_words.setdefault(pair, set()).add(word)`：`setdefault` 的意思是"这个 key 没有就先放个空集合进去，再把它给我"。

> 📌 **划重点：** 三张表是同一个事实的三个视角：`word_freq` 管"每个词几次"，`pair_count` 管"每对几次"（选人用），`pair_words` 管"每对在哪些词里"（干活用）。空间换时间——多用两份内存，省掉每一轮的全量重扫。

### 用真实数字看一眼

拿本周测试用的小语料（`tests/test_w04_bpe_tokenizer.py` 里的 `CORPUS`，low/newer/wider 那串）建表，结果长这样：

```text
word_freq = {'low': 1, ' low': 4, ' lowest': 2, ' newer': 6, ' wider': 3, ' new': 2}

pair_count 前几名：
  (e, r): 9     ← 6 个 " newer" + 3 个 " wider"
  (n, e): 8     ← 6 个 " newer" + 2 个 " new"
  (w, e): 8     ← 6 个 " newer" + 2 个 " lowest"
  (l, o): 7     ← 1 个 "low" + 4 个 " low" + 2 个 " lowest"
  (o, w): 7
  ...

pair_words[(e, r)] = { " newer" 的字节元组, " wider" 的字节元组 }
```

所以第一轮合并的冠军是 `(e, r)`——这正是测试 `test_train_bpe_small` 断言的 `merges[0] == (b"e", b"r")`。

---

## 2.3 主循环：一张图 + 选冠军

整个训练的 pipeline 就是本周 README 里那张图，绿色循环部分对应这里的代码：

![BPE 训练 pipeline：从语料到词表](../../figures/out/w04d1_pipeline.png)

主循环的骨架（参考答案 `reference/bpe.py` 的 `train_bpe`）：

```python
merges: list[tuple[bytes, bytes]] = []
while len(vocab) < vocab_size and pair_count:
    # 选最频繁的对（并列取字典序更大者）
    pair = max(pair_count.items(), key=lambda kv: (kv[1], kv[0]))[0]
    new_token = pair[0] + pair[1]
    vocab[len(vocab)] = new_token
    merges.append(pair)
    # ……增量更新（2.4 节）……
```

逐行讲：

1. **`while len(vocab) < vocab_size and pair_count:`**——两个停止条件：词表满员，**或者**没有任何相邻对可合了（小语料上后者真的会发生：比如语料就一个词，合到最后只剩一个 token，`pair_count` 空了，`max` 对空字典会直接报错，所以要用 `and` 挡在前面）。
2. **`max(pair_count.items(), key=lambda kv: (kv[1], kv[0]))`**——Week 3 见过的老朋友：`kv[1]` 是次数（主标准，越大越好），`kv[0]` 是这对字节本身（次标准，**并列时取字节序更大的**，保证每次跑结果一模一样）。最后 `[0]` 把胜出的"对"从"(对, 次数)"里取出来。
3. **`new_token = pair[0] + pair[1]`**——`bytes` 的 `+` 就是拼接：`b'e' + b'r'` 得 `b'er'`。新 token 的字节 = 两个子的拼接。
4. **`vocab[len(vocab)] = new_token`**——新 token 的 id 就是当前词表长度（0, 1, 2 … 顺次排座，前 256 个是字节，接着是特殊 token，再往后全是合并产物）。
5. **`merges.append(pair)`**——按合并顺序记账。这个**顺序**极其重要，第 3 章编码时全靠它。

---

## 2.4 增量更新：全书最难的一段，拆成五步

选完冠军对（比如 `(e, r)`），现在要更新三张表。**原则一句话：只碰包含这对的词，而且每个词都按"先撤旧账 → 改词 → 记新账"三步走。** 完整代码（参考答案）：

```python
        # 只更新包含这个对的词
        affected = pair_words.pop(pair)
        del pair_count[pair]
        for word in affected:
            freq = word_freq[word]
            # 第 1 步：撤旧账——把这个词贡献的旧 pair 计数全部减掉
            for i in range(len(word) - 1):
                p = (word[i], word[i + 1])
                if p == pair:
                    continue
                pair_count[p] -= freq
                if pair_count[p] == 0:
                    del pair_count[p]
                pair_words[p].discard(word)
            # 第 2 步：词内合并（Week 3 的 merge 逻辑，搬到字节元组上）
            new_word = []
            i = 0
            while i < len(word):
                if i + 1 < len(word) and (word[i], word[i + 1]) == pair:
                    new_word.append(new_token)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            new_word = tuple(new_word)
            # 第 3 步：记新账——更新词频表与新 pair 计数
            del word_freq[word]
            word_freq[new_word] = word_freq.get(new_word, 0) + freq
            for i in range(len(new_word) - 1):
                p = (new_word[i], new_word[i + 1])
                pair_count[p] = pair_count.get(p, 0) + freq
                pair_words.setdefault(p, set()).add(new_word)
```

**第 0 步：找出受灾群众。**

```python
affected = pair_words.pop(pair)
del pair_count[pair]
```

`pop` 是字典的方法："**把这个 key 的值取出来，同时把它从字典里删掉**"（一句话：取出并删除）。`pair_words.pop(pair)` 一下拿到所有包含这对的词——不用扫全语料，这就是 2.2 节建反向索引的回报。被合并的对本身也顺手从 `pair_count` 里删掉：它已经不存在了。

**第 1 步：撤旧账。** 对每个受灾词，把它原来贡献的每一对的计数**减回去**：

- `pair_count[p] -= freq`：注意乘的是词频——这个词出现 6 次，它的每一对就都贡献了 6；
- `if pair_count[p] == 0: del pair_count[p]`：减到 0 的对直接从表里删掉，保持表干净（不然 `max` 每轮还要多看一眼一堆 0 次的对）；
- `pair_words[p].discard(word)`：同时把旧词从"这对的住户名单"里划掉。`discard` 是 set 的方法："**删掉这个元素，它本来就不在也不报错**"（和 `remove` 的区别就在这：remove 找不到会炸，discard 不会）。
- `if p == pair: continue`：被合并的那对已经在第 0 步 pop 掉了，跳过，别对着空气减账。

**为什么必须先撤旧账？** 因为旧词马上要消失了。如果你先记新账再撤旧账，万一新旧词里有相同的对（完全可能），你就分不清哪些计数是旧的、哪些是新的，一减就减错。**先把旧词的账全部清零，它才能安心退出历史舞台。**

**第 2 步：词内合并。** 这段 `while` 循环和 Week 3 的 `merge` 一模一样：从左到右扫，命中 `(word[i], word[i+1]) == pair` 就换成 `new_token`、跳两格，否则原样保留、走一格。唯一的区别是操作对象从"id 列表"变成了"字节元组"。最后 `tuple(new_word)` 把列表转回元组——还记得吗，要当字典 key，必须不可变。

**第 3 步：记新账。** 新词入籍，按同样的规则把它贡献的每一对加进两张表：

- `del word_freq[word]` + `word_freq[new_word] = word_freq.get(new_word, 0) + freq`：旧词删除，新词登记。**为什么要用 `get` 累加而不是直接赋值？** 因为两个不同的旧词，合并后可能撞成同一个新词（比如不同来源的片段殊途同归），这时它们的频率要加起来，直接赋值就把前一个覆盖了。
- 新词里的每一对（比如新生的 `(w, er)`）加进 `pair_count` 和 `pair_words`——下一轮选冠军时它们就是候选了。

### 走一遍：合并 `(e, r)` 之后账目怎么变

用 2.2 节那张表，合并 `(e, r)`（新 token `er`），受灾词是 `" newer"`（6 次）和 `" wider"`（3 次）：

| 账目 | 合并前 | 变化 | 合并后 |
|---|---|---|---|
| `(w, e)` | 8 | `" newer"` 贡献的 6 被撤掉 | 2 |
| `(e, w)` | 6+2=8 里的 6 | 被撤 | `" newer"` 新词又贡献回来 6 |
| `(w, er)` | 不存在 | `" newer"` 新词新贡献 | 6 |
| `(d, er)` | 不存在 | `" wider"` 新词新贡献 | 3 |
| `(e, r)` | 9 | 已 pop | 不存在了 |
| `word_freq` 的 `" newer"` | 6 | 词变形成 `(␣,n,e,w,er)` | 频率 6 原样带走 |

看 `(w, e)` 那一行就明白增量更新的精髓了：**`" lowest"` 没受灾，它贡献的 2 次原地不动**，我们根本没碰它——只做了 6 次减法、几次加法，代替了对全语料的重扫。语料越大，这个省法越夸张。

> ⚠️ **易踩坑（这段代码的三大翻车现场）：**
> 1. **撤账时忘了乘词频** `freq`：只减 1 而不是减 6，计数立刻虚高，后面的冠军全选错；
> 2. **先记新账后撤旧账**：新旧计数混在一起，一减就穿帮（见上面的解释）；
> 3. **合并时忘了改 `pair_words`**：下一轮 `pop` 出来的住户名单里躺着早已不存在的旧词，`word_freq[word]` 直接 KeyError。

> 💡 **你可能会问：每轮 `max(pair_count.items())` 不也是全表扫描吗？**
>
> 是，但它扫的是"不同的对有多少种"（通常几千到几万条），而不是"500 万个字节"。两者差着几个数量级，完全可以接受。工业界会用堆（heap）把这一步也省掉，但那是锦上添花，思路不变。

> 📌 **AI 联系：** "只更新受影响的部分"是大型系统里的通用心法：数据库的索引、前端框架的虚拟 DOM diff、vLLM 的 KV cache，全是同一个思想——**变化是局部的，计算就该是局部的**。你在 BPE 里练的这个直觉，后面 14 周会反复见到。

> 📌 **划重点：** 三个数据结构分工：`word_freq` 去重存词、`pair_count` 选冠军、`pair_words` 找受灾户。增量更新五步：pop 出受灾词 → 撤旧账（减 freq、清零删、discard）→ 词内合并 → 记新账（get 累加）→ 下一轮。顺序错了全错。

---

## 动手练习

1. 实现 `llmlab/bpe.py` 里的 `train_bpe`。建议顺序：先写"建 vocab（含特殊 token 排末尾）→ _split_on_special 切块 → pre_tokenize → word_freq"的准备工作，跑通后再写两张 pair 索引，最后写主循环和增量更新。sync 后跑 `bash scripts/gpu_pytest.sh w04`，确认 `test_train_bpe_small` 和 `test_train_bpe_with_special_tokens` 变绿。
2. 纸笔题：2.2 节的语料里，合并掉 `(e, r)` 之后，`pair_count` 里 `(n, e)` 还剩几次？下一轮冠军是谁？（提示：`" newer"` 变形后 `(n, e)` 还在不在？）
3. 思考题：参考答案里，特殊 token 的词表位置排在 256 个字节之后、合并产物之前（`vocab[256] == b"<|endoftext|>"`）。如果把它排在词表**最末尾**（合并产物之后），会有什么问题？（提示：想想"训练到一半词表满员"的循环条件。）

## 参考答案

第 1 题实现见 `reference/bpe.py` 的 `train_bpe`（卡住 20 分钟再看；这段代码建议看懂后**合上书从头默写**，一次写不对就再来一次，它值得）。

第 2 题：`(n, e)` 还是 8 次——`" newer"` 撤旧账时减了 6，但它变形后的新词 `(␣,n,e,w,er)` 里 `(n, e)` 原样还在，记新账又加回 6；`" new"` 没受灾。下一轮冠军是 `(n, e)`（8 次，和 `(w, e)` 的 2 次拉开了差距）。

第 3 题：循环条件是 `len(vocab) < vocab_size`——新 token 的 id 直接用词表当前长度。如果先把合并产物放进去、特殊 token 排最后，那"词表大小上限"就不包含特殊 token 的座位了，实际容量超编；而且合并产物和特殊 token 的 id 会互相"插队"，全乱。所以**先给特殊 token 留座，再开始合并**。

---

词表和合并规则都训练出来了。下一块拼图：拿到一段**全新的、训练时没见过的**文本，怎么把它编码成 id？为什么"先合并的规则"在编码时拥有最高优先级？下一章讲 rank。

👉 **[第 3 章：编码与解码——encode 和 decode](./03-编码与解码-encode和decode.md)**

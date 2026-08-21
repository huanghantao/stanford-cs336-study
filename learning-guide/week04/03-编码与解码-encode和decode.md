# 第 3 章：编码与解码——encode 和 decode

> 本章你将：
> - 理解 **rank（优先级）**：合并规则的使用顺序，为什么"先学出来的先合"；
> - 写出 `_encode_word`：把一个词编码成 id 序列的核心循环；
> - 用 `_word_cache` 给编码提速：同一个词只算一次；
> - 搞懂 `decode` 的 `errors="replace"`：为什么半个 UTF-8 字符会变成 �，而且这居然是"正确行为"；
> - 见证 BPE 的杀手锏：**任何没见过的文本都能编码**，永不 OOV。

---

## 3.1 训练给了你什么？两件遗产

第 2 章的 `train_bpe` 跑完，你手里有两样东西：

- **`vocab`**：`{id: bytes}`——每个 token 的编号和它的字节内容；
- **`merges`**：`[(bytes, bytes), ...]`——合并规则，**按学出来的先后顺序排列**。

现在来了一段新文本，比如 `"the lowest newer wider"`。要把它变成 id 序列，思路很直接：预分词 → 每个词从单字节开始 → 按合并规则逐步合并 → 查表得 id。

但这里有个微妙的生死问题：**一个词里可能同时有好几对"可合"，先合谁？**

举例。假设某次训练学出的 merges 顺序是 `[(b'o', b'w'), (b'l', b'ow')]`（先学 `ow`，再学 `l+ow`）。现在编码 `"low"`，初始是 `[l, o, w]`：

- 正确做法：先合 `(o, w)` → `[l, ow]`，再合 `(l, ow)` → `[low]`。✅
- 假如你的语料里**碰巧** `(l, o)` 也在 merges 里（别处学来的），"从左到右见谁合谁"的贪心就会先合 `(l, o)` → `[lo, w]`——然后 `(lo, w)` 不在规则表里，**卡死了**，编码成两个 token。❌

同一个词，训练时明明一路合到了 `low`，编码时却停在半路——分词器"言行不一"，这正是 tokenizer bug 里最阴险的一类。

> 📌 **划重点（rank 的定义）：** 解决办法是**永远合并"学得最早"的那对**。规则在 merges 列表里的位置（下标）就叫它的 **rank**：rank 越小，学得越早，编码时优先级越高。训练时的合并历史就是编码时的唯一剧本，不许即兴发挥。

构造 rank 表就一行（在 `Tokenizer.__init__` 里，战场文件已给出）：

```python
self.rank = {pair: i for i, pair in enumerate(merges)}
```

这叫**字典推导式**："{key: value for ... in ...}"，一口气把列表变成字典。`enumerate(merges)` 的作用是"边遍历边给序号"——`merges[0]` 配 0、`merges[1]` 配 1……于是每对都拿到了自己的 rank。顺手再看 `__init__` 里另外两行：`self.id_of = {b: i for i, b in vocab.items()}` 是 vocab 的反向查表（字节 → id）；`self._word_cache = {}` 是 3.4 节的主角，先记住它是个空字典。

---

## 3.2 `_encode_word`：一个词的编码之旅

核心函数，每次处理**一个词**（参考答案 `reference/bpe.py`）：

```python
def _encode_word(self, word: str) -> list[int]:
    """把一个词编码成 id：初始是单字节，然后反复合并 rank 最小的相邻对。"""
    tokens = [bytes([b]) for b in word.encode("utf-8")]
    while len(tokens) > 1:
        best_i, best_rank = -1, None
        for i in range(len(tokens) - 1):
            r = self.rank.get((tokens[i], tokens[i + 1]))
            if r is not None and (best_rank is None or r < best_rank):
                best_rank, best_i = r, i
        if best_i < 0:
            break
        tokens[best_i:best_i + 2] = [tokens[best_i] + tokens[best_i + 1]]
    return [self.id_of[t] for t in tokens]
```

逐段讲：

1. **`tokens = [bytes([b]) for b in word.encode("utf-8")]`**——把词先打成"单字节碎片"。`word.encode("utf-8")` 得到字节串（Week 3 学过的），遍历它拿到每个字节的数值 `b`，`bytes([b])` 再造回"一个字节的 bytes"。比如 `"low"` → `[b'l', b'o', b'w']`；`"你"` → `[b'\xe4', b'\xbd', b'\xa0']`（3 个字节碎片）。
2. **`while len(tokens) > 1:`**——只剩一个 token 就没得合了，停。
3. **中间的 `for` 循环：找"rank 最小的相邻对"。** 对每对相邻的 token，`self.rank.get(...)` 查它的 rank——查不到（这对从没被合并过）返回 `None`，跳过。用 `best_i`、`best_rank` 记住目前的最优。两个变量同时更新的写法 `best_rank, best_i = r, i` 是 Python 的"元组赋值"，一句话：一行给两个变量一起赋值。
4. **`if best_i < 0: break`**——扫完一圈，一对可合的都没有？那就到此为止，剩下的碎片就是最终结果（3.5 节会看到，这正是"没见过的新词"的退路）。
5. **`tokens[best_i:best_i + 2] = [tokens[best_i] + tokens[best_i + 1]]`**——**切片赋值**：把列表里第 `best_i` 到 `best_i+1` 这两格，替换成一格（两个 bytes 拼接成的新 token）。`tokens[2:4] = [x]` 的意思就是"2 号 3 号位下岗，x 上岗"，列表长度减一。
6. **最后 `[self.id_of[t] for t in tokens]`**——每块碎片查表换成 id，收工。

### 手工走一遍（就是测试 `test_tokenizer_uses_merges`）

测试先在 `"low low low low low"` 上训练（vocab_size=258，即合并 2 次），merges 必然是 `[(b'l', b'o'), (b'lo', b'w')]`（`(l,o)` 出现 5 次，先合；之后 `(lo,w)` 出现 5 次，再合）。然后编码 `"low"`：

| 轮次 | tokens | 相邻对的 rank | 动作 |
|---|---|---|---|
| 初始 | `[l, o, w]` | `(l,o)`→0，`(o,w)`→查无此对 | 合 `(l,o)` |
| 第 1 轮后 | `[lo, w]` | `(lo,w)`→1 | 合 `(lo,w)` |
| 第 2 轮后 | `[low]` | 只剩一个，循环结束 | 查表得 id |

结果：`ids == [tok.id_of[b"low"]]`——整个词编码成**一个** id，和测试断言一字不差。

> 💡 **你可能会问：编码时为什么不按"频率最高"来选先合谁，而要用 rank？**
>
> 因为编码时你手里只有孤零零一个词，根本没有全语料的频率可查——频率是训练时的概念。而 rank 正是训练时频率的"化石"：当年频率最高的对最先被合并，排进了 merges 的最前面。按 rank 走，就是原样重演训练时的合并历史，保证编码和训练"言行一致"。

---

## 3.3 `encode`：切块 → 特殊 token 查表 → 逐词编码

有了 `_encode_word`，整个文本的编码就是流水线的组装（参考答案）：

```python
def encode(self, text: str) -> list[int]:
    ids: list[int] = []
    for chunk in _split_on_special(text, self.special_tokens):
        if chunk in self.special_tokens:
            ids.append(self.id_of[chunk.encode("utf-8")])
            continue
        for word in pre_tokenize(chunk):
            cached = self._word_cache.get(word)
            if cached is None:
                cached = self._encode_word(word)
                self._word_cache[word] = cached
            ids.extend(cached)
    return ids
```

对照第 1 章的知识，前三行应该能读懂了：`_split_on_special` 切块，特殊 token 整块直接查表换成它的专属 id（这就是"原子"的落地），普通块走预分词。剩下四行是**词级缓存**：

```python
cached = self._word_cache.get(word)   # 查缓存：这个词以前算过吗？（查不到返回 None）
if cached is None:                    # 没算过
    cached = self._encode_word(word)  # 那就真算一次
    self._word_cache[word] = cached   # 存进缓存，下次直接用
ids.extend(cached)                    # extend = 把列表拆开，逐个追加进 ids
```

**为什么值得缓存？** 真实语料里词的重复率高得惊人：一本几十万词的书，" the" 可能要算几万次——而同一个词的编码结果永远一样（merges 表是固定的）。缓存之后，每种词只算一次，编码整本书的耗时直接砍掉大头。`ids.extend(cached)` 的 `extend` 和 `append` 的区别一句话：`append` 把整个列表当**一个元素**塞进去，`extend` 是把列表**拆开逐个**塞进去——这里要的是后者。

> ⚠️ **易踩坑：** `extend`/`append` 混用是本周测试的红灯高发区：`ids.append(cached)` 会让 ids 变成"列表套列表"（`[[116, 104], ...]`），下游全部挂掉。看到嵌套列表先想这个。

---

## 3.4 `decode`：拼字节，然后宽容一点

解码方向相反，反而简单（参考答案）：

```python
def decode(self, ids: list[int]) -> str:
    # errors="replace"：半个 UTF-8 字符不会炸，显示为 �
    return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")
```

两步：

1. **`b"".join(self.vocab[i] for i in ids)`**：把每个 id 的字节查出来，首尾相接拼成一整条字节串。`b"".join(...)` 读作"用空字节当胶水，把这一串 bytes 粘成一根"。（括号里那个 `for i in ids` 的写法叫**生成器表达式**：和列表推导差不多，但不急着造列表，一个一个往外给——这里只需要知道它能被 join 直接吃掉就行。）
2. **`.decode("utf-8", errors="replace")`**：字节串 → 字符串。

`errors="replace"` 是本节的灵魂。回想 Week 3：一个汉字在 UTF-8 里占 3 个字节（"你" = `0xE4 0xBD 0xA0`）。BPE 的合并是**字节层面**的，完全可能把"你"的前两个字节合成一个 token、第三个字节落单。解码时如果你只解码了部分 id（比如 Week 9 生成时按最大长度截断，一刀切在汉字中间），剩下的半个字符是**非法 UTF-8**，`.decode("utf-8")` 会直接抛异常。

`errors="replace"` 的意思是："解不出来的字节，别炸，用替换字符 � 顶上"。测试 `test_decode_replace_on_broken_bytes` 验证的就是这个：`tok.decode([0xE4]) == "�"`——`0xE4` 是"你"的第一个字节，孤零零一个，解不出来，于是变成 �。

> 📌 **AI 联系：** 你刷 ChatGPT 时偶尔看到输出里有个 �，多半就是这个机制在干活：模型按 token 流式输出，某个 token 正好切在 UTF-8 字符中间，前端等不及完整字节就先渲染了半个字符。这不是 bug，是字节级分词器的"标准副作用"。

---

## 3.5 没见过怎么办：BPE 永不 OOV

Week 3 聊过"按词切"的死穴：OOV（out-of-vocabulary，词表外的词）——碰到没见过的词就傻眼。BPE 的答案是：**没见过就一路退回字节**。

测试 `test_tokenizer_unseen_text` 专门考这个：在英文小语料上训练的 tokenizer，拿去编码 `"zebra 🦓"`——训练时从没见过斑马，更没见过 emoji。会发生什么？

- `"zebra"` 打成单字节后，没有任何一对在 rank 表里（小语料只合过 low/newer/wider 家族），`_encode_word` 里 `best_i` 一直是 -1，直接 break——**7 个单字节 id，原样输出**；
- `🦓` 是 4 个 UTF-8 字节，同理退回 4 个单字节 id；
- decode 时这些单字节拼回去，**一字不差**还原出 `"zebra 🦓"`，roundtrip 测试通过。

这就是字节级 BPE 的兜底设计：词表的前 256 个座位永远是 256 个字节，**任何文本至少能拆成字节来表示**。代价是序列变长（一个没见过的词占好几个 id），但绝不报错、绝不丢信息。

> 📌 **划重点：** encode = 切块 → 特殊 token 查表 → 逐词走 `_encode_word`（反复合 rank 最小的对），`_word_cache` 让重复词只算一次；decode = 拼字节 → `decode("utf-8", errors="replace")`，半个字符显示为 �；没见过的文本退回单字节，BPE 永不 OOV。

---

## 动手练习

1. 实现 `Tokenizer` 的 `encode`、`_encode_word`、`decode` 三个方法（`__init__` 已给出）。sync 后跑 `bash scripts/gpu_pytest.sh w04`，目标是 8 个测试**全部变绿**——尤其注意 `test_tokenizer_roundtrip`（编解码往返）、`test_tokenizer_special_token_encode`（特殊 token 不被切碎）、`test_decode_replace_on_broken_bytes`（�）。
2. 纸笔题：假设 merges 是 `[(b'e', b'r'), (b'n', b'e'), (b'ne', b'w')]`，手工推演 `_encode_word("newer")` 的每一步（提示：第一轮要合的是 `(e, r)` 而不是 `(n, e)`——rank 0 优先）。
3. 思考题：`_word_cache` 的 key 是词字符串。如果先编码一本中文书、再编码一本英文书，缓存会不会"串味"？为什么？

## 参考答案

第 1 题实现见 `reference/bpe.py` 的 `Tokenizer`（卡住 20 分钟再看，看完合上书自己重写）。

第 2 题：初始 `[n, e, w, e, r]`；各对 rank：`(n,e)`→1、`(e,w)`→无、`(w,e)`→无、`(e,r)`→**0**，所以先合 `(e,r)` 得 `[n, e, w, er]`；再合 rank 1 的 `(n,e)` 得 `[ne, w, er]`；再合 rank 2 的 `(ne,w)` 得 `[new, er]`；`(new, er)` 不在表里，结束。**注意第一轮先合的是位置靠后的 `(e,r)`**——这就是"按 rank 不按位置"的活例子。

第 3 题：不会串味。缓存的 key 是词的内容本身（`"你"` 和 `"the"` 是不同的 key），而且编码结果只由 merges 表决定、与先后顺序无关——同一个词任何时候算，答案都一样。这正是缓存安全的前提：**纯函数才能缓存**。

---

至此，分词器的全部零件都已就位。下一章是真刀真枪的实战：先把 8 个测试跑绿，然后在 TinyStories 真实语料上训练你自己的词表，亲眼看 `er`、`the`、`and` 被挖出来。

👉 **[第 4 章：动手实战——在真实语料上训练词表](./04-动手实战-在真实语料上训练词表.md)**

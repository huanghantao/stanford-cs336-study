"""Week 3-4 · BPE 分词器：从字节到词表（参考答案）。

对应 learning-guide/week03（原理）与 week4（实现）。
整体 pipeline：
    文本 → UTF-8 字节 → 初始 256 词表 → 反复合并最常见相邻对 → 词表 + 合并规则
    编码：预分词 → 每个词内按合并规则（rank 小的先合）→ id 序列
"""

import regex as re

# GPT-2 的预分词正则（把文本先切成"词"，BPE 合并绝不跨越词边界）
GPT2_PATTERN = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


# ---------- Week 3：字节与玩具版 BPE ----------

def text_to_bytes(text: str) -> list[int]:
    """字符串 → UTF-8 字节 id 列表（每个 id 在 0..255）。"""
    return list(text.encode("utf-8"))


def bytes_to_text(ids: list[int]) -> str:
    """字节 id 列表 → 字符串。"""
    return bytes(ids).decode("utf-8")


def count_pairs(ids: list[int]) -> dict[tuple[int, int], int]:
    """统计序列里每个相邻对出现了几次。"""
    counts: dict[tuple[int, int], int] = {}
    for i in range(len(ids) - 1):
        pair = (ids[i], ids[i + 1])
        counts[pair] = counts.get(pair, 0) + 1
    return counts


def most_frequent_pair(counts: dict[tuple[int, int], int]) -> tuple[int, int]:
    """返回出现次数最多的相邻对；并列时取字典序更大的（保证结果确定）。"""
    return max(counts.items(), key=lambda kv: (kv[1], kv[0]))[0]


def merge(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """把序列里所有（从左到右、不重叠的）pair 替换成 new_id。"""
    out = []
    i = 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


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


# ---------- Week 4：带预分词的完整 BPE ----------

def pre_tokenize(text: str) -> list[str]:
    """用 GPT-2 正则把文本切成"词"（合并永远不跨越这些边界）。"""
    return re.findall(GPT2_PATTERN, text)


def _split_on_special(text: str, special_tokens: list[str]) -> list[str]:
    """按特殊 token 切文本，特殊 token 本身也保留在结果里。"""
    if not special_tokens:
        return [text]
    # 长的先匹配，避免 <|endoftext|> 被 <|end|> 截胡
    pattern = "(" + "|".join(re.escape(t) for t in sorted(special_tokens, key=len, reverse=True)) + ")"
    return re.split(pattern, text)


def train_bpe(text: str, vocab_size: int, special_tokens: list[str] | None = None):
    """完整版 BPE 训练。

    返回 (vocab, merges)；vocab 初始为 256 个字节 + 特殊 token（排在末尾），
    然后反复合并直到 len(vocab) == vocab_size。

    高效实现的三个数据结构：
        word_freq:  词（字节元组）→ 出现次数（预分词后相同的词只存一份）
        pair_count: 相邻对 → 总次数（= 各词内次数 × 词频 之和）
        pair_words: 相邻对 → 包含它的词的集合（合并时只动这些词，不用扫全语料）
    """
    special_tokens = special_tokens or []
    vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
    for tok in special_tokens:
        vocab[len(vocab)] = tok.encode("utf-8")

    # 预分词 + 词频统计
    word_freq: dict[tuple[bytes, ...], int] = {}
    for chunk in _split_on_special(text, special_tokens):
        if chunk in special_tokens:
            continue
        for word in pre_tokenize(chunk):
            key = tuple(bytes([b]) for b in word.encode("utf-8"))
            word_freq[key] = word_freq.get(key, 0) + 1

    # 建 pair 索引
    pair_count: dict[tuple[bytes, bytes], int] = {}
    pair_words: dict[tuple[bytes, bytes], set] = {}
    for word, freq in word_freq.items():
        for i in range(len(word) - 1):
            pair = (word[i], word[i + 1])
            pair_count[pair] = pair_count.get(pair, 0) + freq
            pair_words.setdefault(pair, set()).add(word)

    merges: list[tuple[bytes, bytes]] = []
    while len(vocab) < vocab_size and pair_count:
        # 选最频繁的对（并列取字典序更大者）
        pair = max(pair_count.items(), key=lambda kv: (kv[1], kv[0]))[0]
        new_token = pair[0] + pair[1]
        vocab[len(vocab)] = new_token
        merges.append(pair)

        # 只更新包含这个对的词
        affected = pair_words.pop(pair)
        del pair_count[pair]
        for word in affected:
            freq = word_freq[word]
            # 先把这个词贡献的旧 pair 计数全部撤掉（被合并的那对已经 pop 掉了，跳过）
            for i in range(len(word) - 1):
                p = (word[i], word[i + 1])
                if p == pair:
                    continue
                pair_count[p] -= freq
                if pair_count[p] == 0:
                    del pair_count[p]
                pair_words[p].discard(word)
            # 词内合并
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
            # 更新词频表与新 pair 计数
            del word_freq[word]
            word_freq[new_word] = word_freq.get(new_word, 0) + freq
            for i in range(len(new_word) - 1):
                p = (new_word[i], new_word[i + 1])
                pair_count[p] = pair_count.get(p, 0) + freq
                pair_words.setdefault(p, set()).add(new_word)

    return vocab, merges


class Tokenizer:
    """BPE 分词器：encode（文本 → id）与 decode（id → 文本）。"""

    def __init__(self, vocab: dict[int, bytes], merges: list[tuple[bytes, bytes]],
                 special_tokens: list[str] | None = None):
        self.vocab = vocab
        self.merges = merges
        self.special_tokens = special_tokens or []
        # 合并规则的"优先级"：越先合并的 rank 越小，编码时优先使用
        self.rank = {pair: i for i, pair in enumerate(merges)}
        self.id_of = {b: i for i, b in vocab.items()}
        # 词级缓存：同一个词只算一次合并（大语料里重复词非常多）
        self._word_cache: dict[str, list[int]] = {}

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

    def decode(self, ids: list[int]) -> str:
        # errors="replace"：半个 UTF-8 字符不会炸，显示为 �
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")

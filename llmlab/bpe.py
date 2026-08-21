"""Week 3-4 · BPE 分词器：从字节到词表（战场版：函数体待你实现）。

按 learning-guide/week03（原理）与 week4（实现）的指示逐个实现。
整体 pipeline：
    文本 → UTF-8 字节 → 初始 256 词表 → 反复合并最常见相邻对 → 词表 + 合并规则
    编码：预分词 → 每个词内按合并规则（rank 小的先合）→ id 序列
"""

import regex as re

# GPT-2 的预分词正则（把文本先切成"词"，BPE 合并绝不跨越词边界）
GPT2_PATTERN = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


# ---------- Week 3：字节与玩具版 BPE ----------

def text_to_bytes(text: str) -> list[int]:
    """字符串 → UTF-8 字节 id 列表（每个 id 在 0..255）。提示：text.encode("utf-8")。"""
    raise NotImplementedError("TODO: Week 3 —— 文本转字节")


def bytes_to_text(ids: list[int]) -> str:
    """字节 id 列表 → 字符串。提示：bytes(ids).decode("utf-8")。"""
    raise NotImplementedError("TODO: Week 3 —— 字节转文本")


def count_pairs(ids: list[int]) -> dict[tuple[int, int], int]:
    """统计序列里每个相邻对出现了几次。提示：遍历 i 从 0 到 len-2，对 (ids[i], ids[i+1]) 计数。"""
    raise NotImplementedError("TODO: Week 3 —— 统计相邻对")


def most_frequent_pair(counts: dict[tuple[int, int], int]) -> tuple[int, int]:
    """返回出现次数最多的相邻对；并列时取字典序更大的（保证结果确定）。

    提示：max(counts.items(), key=lambda kv: (kv[1], kv[0]))。
    """
    raise NotImplementedError("TODO: Week 3 —— 找最频繁的对")


def merge(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """把序列里所有（从左到右、不重叠的）pair 替换成 new_id。

    提示：用 while 循环手动走下标 i；命中就 append(new_id) 且 i += 2，否则 append(ids[i]) 且 i += 1。
    例：merge([1,1,1], (1,1), 2) == [2, 1]（只合最左边那对）。
    """
    raise NotImplementedError("TODO: Week 3 —— 合并")


def train_bpe_toy(text: str, num_merges: int):
    """玩具版 BPE：直接在整段文本的字节序列上合并 num_merges 次。

    返回 (vocab, merges)：vocab 是 {id: bytes}，merges 是 [(bytes, bytes), ...]（按合并顺序）。
    步骤：初始 vocab = {0..255 各字节}；每轮 count_pairs → most_frequent_pair → merge，
    并把新 id 的字节（两个子的拼接）记进 vocab 和 merges。
    """
    raise NotImplementedError("TODO: Week 3 —— 玩具版 BPE 训练")


# ---------- Week 4：带预分词的完整 BPE ----------

def pre_tokenize(text: str) -> list[str]:
    """用 GPT-2 正则把文本切成"词"（合并永远不跨越这些边界）。提示：re.findall(GPT2_PATTERN, text)。"""
    raise NotImplementedError("TODO: Week 4 —— 预分词")


def train_bpe(text: str, vocab_size: int, special_tokens: list[str] | None = None):
    """完整版 BPE 训练，返回 (vocab, merges)。

    步骤（教程 Week 4 第 2 章会带你一步步写）：
      1. vocab = 256 个字节 + 特殊 token（排在末尾）；
      2. 先按特殊 token 把文本切块（特殊 token 不参与合并），每块内用 GPT2_PATTERN 预分词，
         统计"词 → 次数"表 word_freq（词用 bytes 元组表示，如 (b'l', b'o', b'w')）；
      3. 建两个索引：pair_count（对 → 总次数）、pair_words（对 → 包含它的词的集合）；
      4. 循环直到 len(vocab) == vocab_size：选最频繁的对 → 造新 token 进 vocab、记进 merges
         → 只更新包含该对的词（撤旧计数、词内合并、加新计数）。
    """
    raise NotImplementedError("TODO: Week 4 —— 完整 BPE 训练")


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
        """文本 → id 列表。

        步骤：按特殊 token 切块；特殊 token 直接查表；其余块预分词后逐词调 _encode_word。
        提示：用 self._word_cache 缓存"词 → id 列表"，重复的词不重复算。
        """
        raise NotImplementedError("TODO: Week 4 —— 编码")

    def _encode_word(self, word: str) -> list[int]:
        """把一个词编码成 id：初始是单字节列表，然后反复合并 rank 最小的相邻对，直到没有可合的。"""
        raise NotImplementedError("TODO: Week 4 —— 词内编码")

    def decode(self, ids: list[int]) -> str:
        """id 列表 → 文本：把每个 id 的字节拼起来再 decode（errors="replace" 防半个字符报错）。"""
        raise NotImplementedError("TODO: Week 4 —— 解码")

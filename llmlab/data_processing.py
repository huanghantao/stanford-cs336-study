"""Week 15 · 数据决定上限：清洗、去重、去污染（战场版）。

对应 learning-guide/week15。只用标准库 + numpy，所有函数都能在小例子上手算验证。
"""

import hashlib
import html.parser
import random


class _TextExtractor(html.parser.HTMLParser):
    """简单的 HTML→纯文本抽取器：跳过 script/style，收集文本节点（已给定）。"""

    def __init__(self):
        super().__init__()
        self._skip_depth = 0
        self.parts: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self._skip_depth += 1

    def handle_endtag(self, tag):
        if tag in ("script", "style") and self._skip_depth > 0:
            self._skip_depth -= 1

    def handle_data(self, data):
        if self._skip_depth == 0:
            self.parts.append(data)


def extract_text_from_html(html_text: str) -> str:
    """把 HTML 变成纯文本（去掉标签、script、style），空白压缩成单空格。

    提示：用上面给的 _TextExtractor；feed 之后 " ".join("".join(parts).split())。
    """
    raise NotImplementedError("TODO: Week 15 —— HTML 抽取")


def exact_dedup(lines: list[str]) -> list[str]:
    """精确去重：保留第一次出现的行，保持原顺序。提示：一个 seen 集合。"""
    raise NotImplementedError("TODO: Week 15 —— 精确去重")


def shingles(text: str, n: int = 3) -> set[tuple[str, ...]]:
    """把文本切成词级 n-gram 集合（shingles）。提示：text.split() 后滑窗。"""
    raise NotImplementedError("TODO: Week 15 —— shingles")


def jaccard_similarity(a: set, b: set) -> float:
    """Jaccard 相似度：|A∩B| / |A∪B|；两个空集定义为 1.0。"""
    raise NotImplementedError("TODO: Week 15 —— Jaccard")


_PRIME = (1 << 61) - 1  # 梅森素数，做哈希的模数


def _hash_str(s: str) -> int:
    return int(hashlib.md5(s.encode("utf-8")).hexdigest(), 16)


def minhash_signature(shingle_set: set, num_perm: int = 64, seed: int = 0) -> list[int]:
    """MinHash 签名：num_perm 个随机哈希函数，每个取"集合里哈希值最小"的那个。

    提示：
    - rng = random.Random(seed)，生成 num_perm 对 (a, b)：a ∈ [1, p)，b ∈ [0, p)；
    - 集合元素先各算一次 _hash_str（tuple 元素先 " ".join）；
    - 每个 (a, b) 取 min((a*v + b) % _PRIME)；空集合返回 [_PRIME] * num_perm。
    """
    raise NotImplementedError("TODO: Week 15 —— MinHash")


def lsh_candidates(signatures: list[list[int]], bands: int) -> set[tuple[int, int]]:
    """LSH 分桶：把签名切成 bands 段，同段完全相同的文档对进入候选集。

    提示：每段 rows = num_perm // bands；用 dict 把"段的元组 → 文档下标列表"分桶；
    桶里超过一个文档就两两加入候选（下标小的在前）。
    """
    raise NotImplementedError("TODO: Week 15 —— LSH 分桶")


def ngram_overlap_ratio(text: str, reference_texts: list[str], n: int = 8) -> float:
    """text 的词级 n-gram 里有多少比例出现在参考文本里（去污染指标）。

    提示：shingles(text, n) ∩ 所有参考的 shingles 并集，除以 text 的 shingles 数。
    """
    raise NotImplementedError("TODO: Week 15 —— n-gram 去污染")

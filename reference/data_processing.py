"""Week 15 · 数据决定上限：清洗、去重、去污染（参考答案）。

对应 learning-guide/week15。只用标准库 + numpy，所有函数都能在小例子上手算验证。
"""

import hashlib
import html.parser
import random


class _TextExtractor(html.parser.HTMLParser):
    """简单的 HTML→纯文本抽取器：跳过 script/style，收集文本节点。"""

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
    """把 HTML 变成纯文本（去掉标签、script、style），空白压缩成单空格。"""
    parser = _TextExtractor()
    parser.feed(html_text)
    return " ".join("".join(parser.parts).split())


def exact_dedup(lines: list[str]) -> list[str]:
    """精确去重：保留第一次出现的行，保持原顺序。"""
    seen = set()
    out = []
    for line in lines:
        if line not in seen:
            seen.add(line)
            out.append(line)
    return out


def shingles(text: str, n: int = 3) -> set[tuple[str, ...]]:
    """把文本切成词级 n-gram 集合（shingles）。"""
    words = text.split()
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def jaccard_similarity(a: set, b: set) -> float:
    """Jaccard 相似度：|A∩B| / |A∪B|；两个空集定义为 1.0。"""
    if not a and not b:
        return 1.0
    union = a | b
    if not union:
        return 1.0
    return len(a & b) / len(union)


_PRIME = (1 << 61) - 1  # 梅森素数，做哈希的模数


def _hash_str(s: str) -> int:
    return int(hashlib.md5(s.encode("utf-8")).hexdigest(), 16)


def minhash_signature(shingle_set: set, num_perm: int = 64, seed: int = 0) -> list[int]:
    """MinHash 签名：num_perm 个随机哈希函数，每个取"集合里哈希值最小"的那个。

    直觉：两个集合越像，它们的最小哈希值越容易撞在同一个元素上，
    所以签名里相同位置的比例 ≈ Jaccard 相似度。
    哈希族：h(x) = (a·x + b) mod p（a, b 由 seed 确定，保证结果可复现）。
    """
    rng = random.Random(seed)
    perms = [(rng.randrange(1, _PRIME), rng.randrange(0, _PRIME)) for _ in range(num_perm)]
    if not shingle_set:
        return [_PRIME] * num_perm
    vals = [_hash_str(" ".join(s) if isinstance(s, tuple) else str(s)) for s in shingle_set]
    return [min((a * v + b) % _PRIME for v in vals) for a, b in perms]


def lsh_candidates(signatures: list[list[int]], bands: int) -> set[tuple[int, int]]:
    """LSH 分桶：把签名切成 bands 段，同段完全相同的文档对进入候选集。

    返回候选文档对的下标集合 (i, j)（i < j）。
    """
    if not signatures:
        return set()
    num_perm = len(signatures[0])
    assert num_perm % bands == 0, "签名长度必须能被 bands 整除"
    rows = num_perm // bands
    candidates = set()
    for band in range(bands):
        buckets: dict[tuple, list[int]] = {}
        lo, hi = band * rows, (band + 1) * rows
        for i, sig in enumerate(signatures):
            key = tuple(sig[lo:hi])
            buckets.setdefault(key, []).append(i)
        for inds in buckets.values():
            for x in range(len(inds)):
                for y in range(x + 1, len(inds)):
                    candidates.add((inds[x], inds[y]))
    return candidates


def ngram_overlap_ratio(text: str, reference_texts: list[str], n: int = 8) -> float:
    """text 的词级 n-gram 里有多少比例出现在参考文本（评测集）里——去污染指标。

    0.0 = 完全没泄漏；越接近 1 说明偷看得越多。
    """
    test_grams = shingles(text, n)
    if not test_grams:
        return 0.0
    ref_grams: set = set()
    for ref in reference_texts:
        ref_grams |= shingles(ref, n)
    return len(test_grams & ref_grams) / len(test_grams)

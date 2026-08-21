"""Week 15 测试：数据处理工具。"""


def test_extract_text_from_html(mod):
    dp = mod("data_processing")
    html = """<html><head><style>body { color: red }</style></head>
    <body><h1>Hello</h1><p>World <b>peace</b></p>
    <script>var x = 1;</script></body></html>"""
    text = dp.extract_text_from_html(html)
    assert "Hello" in text and "World" in text and "peace" in text
    assert "color" not in text and "var x" not in text
    assert "<" not in text


def test_exact_dedup(mod):
    dp = mod("data_processing")
    lines = ["a", "b", "a", "c", "b"]
    assert dp.exact_dedup(lines) == ["a", "b", "c"]


def test_shingles(mod):
    dp = mod("data_processing")
    s = dp.shingles("a b c d", n=2)
    assert s == {("a", "b"), ("b", "c"), ("c", "d")}
    assert dp.shingles("a b", n=3) == set()


def test_jaccard(mod):
    dp = mod("data_processing")
    assert dp.jaccard_similarity({1, 2, 3}, {2, 3, 4}) == 0.5
    assert dp.jaccard_similarity(set(), set()) == 1.0
    assert dp.jaccard_similarity({1}, {2}) == 0.0


def test_minhash_identical_sets(mod):
    dp = mod("data_processing")
    s = dp.shingles("the quick brown fox jumps", n=2)
    assert dp.minhash_signature(s, num_perm=32, seed=1) == dp.minhash_signature(s, num_perm=32, seed=1)


def test_minhash_estimates_jaccard(mod):
    dp = mod("data_processing")
    # 两个 Jaccard ≈ 0.75 的集合
    a = {("w", str(i)) for i in range(100)}
    b = {("w", str(i)) for i in range(25, 125)}
    # |交|=75, |并|=125 → 0.6
    sig_a = dp.minhash_signature(a, num_perm=256, seed=0)
    sig_b = dp.minhash_signature(b, num_perm=256, seed=0)
    agree = sum(x == y for x, y in zip(sig_a, sig_b)) / 256
    assert abs(agree - 0.6) < 0.15


def test_lsh_candidates(mod):
    dp = mod("data_processing")
    # 文档 0 和 1 完全一样，2 不同
    s0 = dp.minhash_signature(dp.shingles("the cat sat on the mat", 2), 32, 0)
    s1 = dp.minhash_signature(dp.shingles("the cat sat on the mat", 2), 32, 0)
    s2 = dp.minhash_signature(dp.shingles("completely different words here today", 2), 32, 0)
    cands = dp.lsh_candidates([s0, s1, s2], bands=8)
    assert (0, 1) in cands
    assert (0, 2) not in cands and (1, 2) not in cands


def test_ngram_overlap_ratio(mod):
    dp = mod("data_processing")
    eval_text = ["the quick brown fox jumps over the lazy dog"]
    # 完全照抄 → 1.0
    assert dp.ngram_overlap_ratio("the quick brown fox jumps over the lazy dog", eval_text, n=3) == 1.0
    # 完全无关 → 0.0
    assert dp.ngram_overlap_ratio("nothing shared with reference at all", eval_text, n=3) == 0.0
    # 一半 n-gram 重合
    ratio = dp.ngram_overlap_ratio("the quick brown fox runs fast today", eval_text, n=3)
    assert 0.0 < ratio < 1.0

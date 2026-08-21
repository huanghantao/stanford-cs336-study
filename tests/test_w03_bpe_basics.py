"""Week 3 测试：字节与玩具版 BPE。"""


def test_text_to_bytes_ascii(mod):
    bpe = mod("bpe")
    assert bpe.text_to_bytes("abc") == [97, 98, 99]


def test_text_to_bytes_chinese(mod):
    bpe = mod("bpe")
    # "你" 的 UTF-8 是 3 个字节：0xE4 0xBD 0xA0
    assert bpe.text_to_bytes("你") == [0xE4, 0xBD, 0xA0]
    assert len(bpe.text_to_bytes("你好")) == 6


def test_bytes_roundtrip(mod):
    bpe = mod("bpe")
    text = "Hello, 世界！🌍"
    assert bpe.bytes_to_text(bpe.text_to_bytes(text)) == text


def test_count_pairs(mod):
    bpe = mod("bpe")
    assert bpe.count_pairs([1, 2, 1, 2, 1]) == {(1, 2): 2, (2, 1): 2}
    assert bpe.count_pairs([5]) == {}
    assert bpe.count_pairs([]) == {}


def test_most_frequent_pair(mod):
    bpe = mod("bpe")
    assert bpe.most_frequent_pair({(1, 2): 2, (2, 1): 3}) == (2, 1)
    # 并列时取字典序更大的
    assert bpe.most_frequent_pair({(0, 1): 2, (1, 2): 2}) == (1, 2)


def test_merge(mod):
    bpe = mod("bpe")
    assert bpe.merge([1, 2, 3, 1, 2], (1, 2), 4) == [4, 3, 4]
    # 重叠情况：从左到右、不重叠
    assert bpe.merge([1, 1, 1], (1, 1), 2) == [2, 1]
    assert bpe.merge([1, 1, 1, 1], (1, 1), 2) == [2, 2]


def test_train_bpe_toy_one_merge(mod):
    bpe = mod("bpe")
    vocab, merges = bpe.train_bpe_toy("abababab", 1)
    assert merges == [(b"a", b"b")]
    assert vocab[256] == b"ab"
    assert len(vocab) == 257


def test_train_bpe_toy_multi_merge(mod):
    bpe = mod("bpe")
    vocab, merges = bpe.train_bpe_toy("abababab", 2)
    # 第二次把 ab ab 合成 abab
    assert merges[1] == (b"ab", b"ab")
    assert vocab[257] == b"abab"

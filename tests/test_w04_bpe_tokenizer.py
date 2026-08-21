"""Week 4 测试：完整 BPE 训练与分词器。"""

CORPUS = "low low low low low lowest lowest newer newer newer newer newer newer wider wider wider new new"


def test_pre_tokenize(mod):
    bpe = mod("bpe")
    assert bpe.pre_tokenize("Hello world!") == ["Hello", " world", "!"]
    # 撇号缩略词不切分
    assert bpe.pre_tokenize("I'm ok") == ["I", "'m", " ok"]


def test_train_bpe_small(mod):
    bpe = mod("bpe")
    vocab, merges = bpe.train_bpe(CORPUS, vocab_size=260, special_tokens=[])
    assert len(vocab) == 260
    assert len(merges) == 4
    # 该语料里 (e,r) 出现 9 次（newer×6 + wider×3），是最频繁的相邻对
    assert merges[0] == (b"e", b"r")
    # 合出来的新 token 都进了词表
    assert b"er" in vocab.values()
    assert b"new" in vocab.values()


def test_train_bpe_with_special_tokens(mod):
    bpe = mod("bpe")
    vocab, merges = bpe.train_bpe(CORPUS + " <|endoftext|>", vocab_size=260,
                                  special_tokens=["<|endoftext|>"])
    # 特殊 token 排在 256 字节之后、合并产物之前
    assert vocab[256] == b"<|endoftext|>"
    # 特殊 token 绝不参与合并
    assert all(b"<|endoftext|>" not in m for m in merges)


def test_tokenizer_roundtrip(mod):
    bpe = mod("bpe")
    vocab, merges = bpe.train_bpe(CORPUS, vocab_size=264, special_tokens=["<|endoftext|>"])
    tok = bpe.Tokenizer(vocab, merges, special_tokens=["<|endoftext|>"])
    text = "the lowest newer wider"
    assert tok.decode(tok.encode(text)) == text


def test_tokenizer_uses_merges(mod):
    bpe = mod("bpe")
    vocab, merges = bpe.train_bpe("low " * 5, vocab_size=258, special_tokens=[])
    tok = bpe.Tokenizer(vocab, merges)
    ids = tok.encode("low")
    # 两次合并：(l,o) 与 (lo,w)，"low" 应编码成单个 id
    assert ids == [tok.id_of[b"low"]]


def test_tokenizer_special_token_encode(mod):
    bpe = mod("bpe")
    vocab, merges = bpe.train_bpe(CORPUS, vocab_size=260, special_tokens=["<|endoftext|>"])
    tok = bpe.Tokenizer(vocab, merges, special_tokens=["<|endoftext|>"])
    ids = tok.encode("low<|endoftext|>new")
    assert tok.id_of[b"<|endoftext|>"] in ids
    assert tok.decode(ids) == "low<|endoftext|>new"


def test_tokenizer_unseen_text(mod):
    bpe = mod("bpe")
    vocab, merges = bpe.train_bpe(CORPUS, vocab_size=264, special_tokens=[])
    tok = bpe.Tokenizer(vocab, merges)
    # 训练时没见过的文本也能编码（退化成字节），且能解码回来
    text = "zebra 🦓"
    assert tok.decode(tok.encode(text)) == text


def test_decode_replace_on_broken_bytes(mod):
    bpe = mod("bpe")
    vocab, merges = bpe.train_bpe("hello world", vocab_size=257, special_tokens=[])
    tok = bpe.Tokenizer(vocab, merges)
    # 0xE4 是"你"的第一个字节，单独解码应是替换字符 �
    assert tok.decode([0xE4]) == "�"

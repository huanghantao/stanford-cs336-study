"""Week 7 测试：组装 Transformer LM。"""

import torch


def _tiny_lm(tf, vocab=32, d=16, layers=2, heads=4, d_ff=48):
    return tf.TransformerLM(vocab_size=vocab, d_model=d, num_layers=layers,
                            num_heads=heads, d_ff=d_ff, max_seq_len=16)


def test_mha_shape(mod):
    tf = mod("transformer")
    mha = tf.MultiHeadSelfAttention(d_model=16, num_heads=4)
    x = torch.randn(2, 5, 16)
    assert mha(x).shape == (2, 5, 16)


def test_mha_is_causal(mod):
    tf = mod("transformer")
    torch.manual_seed(0)
    mha = tf.MultiHeadSelfAttention(d_model=16, num_heads=4)
    x = torch.randn(1, 6, 16)
    out1 = mha(x)
    x2 = x.clone()
    x2[0, 5] += 10  # 改动最后一个位置
    out2 = mha(x2)
    # 前面的位置不应受影响
    assert torch.allclose(out1[0, :5], out2[0, :5], atol=1e-5)


def test_block_residual_identity(mod):
    tf = mod("transformer")
    torch.manual_seed(0)
    block = tf.TransformerBlock(d_model=16, num_heads=4, d_ff=32)
    # 把注意力输出投影和 FFN 输出投影清零 → 块退化为恒等映射（残差的教学点）
    with torch.no_grad():
        block.attn.o_proj.weight.zero_()
        block.ffn.w2.weight.zero_()
    x = torch.randn(2, 4, 16)
    assert torch.allclose(block(x), x, atol=1e-6)


def test_lm_logits_shape(mod):
    tf = mod("transformer")
    lm = _tiny_lm(tf)
    ids = torch.randint(0, 32, (2, 7))
    logits = lm(ids)
    assert logits.shape == (2, 7, 32)


def test_lm_is_causal(mod):
    tf = mod("transformer")
    torch.manual_seed(0)
    lm = _tiny_lm(tf)
    ids = torch.randint(0, 32, (1, 8))
    logits1 = lm(ids)
    ids2 = ids.clone()
    ids2[0, 7] = (ids2[0, 7] + 1) % 32
    logits2 = lm(ids2)
    assert torch.allclose(logits1[0, :7], logits2[0, :7], atol=1e-5)


def test_num_parameters(mod):
    tf = mod("transformer")
    lm = _tiny_lm(tf)
    # 手算：embedding 32×16 + lm_head 16×32 + 每块(ln1 16 + attn 4×16×16 + ln2 16 + ffn 3×16×48)
    # + 最后 ln 16
    per_block = 16 + 4 * 16 * 16 + 16 + 3 * 16 * 48
    expected = 32 * 16 + 16 * 32 + 2 * per_block + 16
    assert tf.num_parameters(lm) == expected


def test_lm_forward_deterministic(mod):
    tf = mod("transformer")
    torch.manual_seed(42)
    lm = _tiny_lm(tf)
    ids = torch.randint(0, 32, (1, 5))
    out1 = lm(ids)
    torch.manual_seed(42)
    lm2 = _tiny_lm(tf)
    out2 = lm2(ids)
    assert torch.allclose(out1, out2)

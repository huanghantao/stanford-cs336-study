"""Week 9 测试：温度、top-p、自回归生成。"""

import torch


class _FakeModel:
    """假模型：永远对 id=3 给最高 logit、id=1 次之，并记录自己看到的序列长度。"""

    def __init__(self, vocab=6, eos_boost_after=None):
        self.vocab = vocab
        self.seen_lengths = []
        self.calls = 0

    def __call__(self, ids):
        self.calls += 1
        self.seen_lengths.append(ids.shape[1])
        logits = torch.zeros(1, ids.shape[1], self.vocab)
        logits[0, -1, 3] = 10.0
        logits[0, -1, 1] = 5.0
        return logits


class _EosAfterTwo(_FakeModel):
    """前两次预测 id=3，之后预测 eos(id=4)——用来测提前停止。"""

    def __call__(self, ids):
        logits = super().__call__(ids)
        if self.calls > 2:
            logits[0, -1, 3] = 0.0
            logits[0, -1, 4] = 10.0
        return logits


def test_temperature_sharpens(mod):
    g = mod("generation")
    logits = torch.tensor([2.0, 1.0, 0.0])
    cold = g.softmax_with_temperature(logits, 0.5)
    hot = g.softmax_with_temperature(logits, 2.0)
    assert cold[0] > g.softmax_with_temperature(logits, 1.0)[0]
    assert hot[0] < g.softmax_with_temperature(logits, 1.0)[0]
    # 温度极低时接近 one-hot
    icy = g.softmax_with_temperature(logits, 1e-3)
    assert icy[0].item() > 0.999


def test_top_p_filter(mod):
    g = mod("generation")
    probs = torch.tensor([0.5, 0.3, 0.15, 0.05])
    out = g.top_p_filter(probs, 0.8)
    # 保留 0.5 和 0.3（累积 0.8），归一化
    assert torch.allclose(out, torch.tensor([0.625, 0.375, 0.0, 0.0]), atol=1e-6)
    # p=1.0 不变
    assert torch.allclose(g.top_p_filter(probs, 1.0), probs)


def test_top_p_keeps_at_least_one(mod):
    g = mod("generation")
    probs = torch.tensor([0.9, 0.05, 0.05])
    out = g.top_p_filter(probs, 0.1)
    assert torch.allclose(out, torch.tensor([1.0, 0.0, 0.0]))


def test_sample_respects_probs(mod):
    g = mod("generation")
    probs = torch.tensor([0.0, 0.0, 1.0, 0.0])
    gen = torch.Generator().manual_seed(0)
    for _ in range(10):
        assert g.sample_token(probs, gen) == 2


def test_generate_greedy_deterministic(mod):
    g = mod("generation")
    model = _FakeModel()
    out = g.generate(model, [0, 1], max_new_tokens=5, temperature=0)
    assert out == [0, 1, 3, 3, 3, 3, 3]  # prompt + 5 个 3


def test_generate_stops_at_eos(mod):
    g = mod("generation")
    model = _EosAfterTwo()
    out = g.generate(model, [0], max_new_tokens=10, temperature=0, eos_id=4)
    assert out == [0, 3, 3, 4]  # 两次 3 之后出 eos，停止


def test_generate_respects_max_context(mod):
    g = mod("generation")
    model = _FakeModel()
    prompt = list(range(10))
    g.generate(model, prompt, max_new_tokens=3, temperature=0, max_context=4)
    # 第一次看到 4（裁剪后的窗口），之后每次也只多 1 但仍被裁到 4
    assert all(L <= 4 for L in model.seen_lengths)
    assert model.seen_lengths[0] == 4

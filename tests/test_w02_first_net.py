"""Week 2 测试：第一个 PyTorch 神经网络。"""

import torch


def test_mse_loss(mod):
    fn = mod("first_net")
    pred = torch.tensor([[1.0], [2.0], [3.0]])
    target = torch.tensor([[1.0], [2.0], [5.0]])
    # (0 + 0 + 4) / 3
    assert torch.allclose(fn.mse_loss(pred, target), torch.tensor(4.0 / 3.0))


def test_net_shapes(mod):
    fn = mod("first_net")
    net = fn.TwoLayerNet(2, 8, 1)
    X = torch.randn(5, 2)
    out = net(X)
    assert out.shape == (5, 1)
    # 应该有两组权重 + 两组偏置
    n_params = sum(p.numel() for p in net.parameters())
    assert n_params == (2 * 8 + 8) + (8 * 1 + 1)


def test_train_step_decreases_loss(mod):
    fn = mod("first_net")
    torch.manual_seed(0)
    net = fn.TwoLayerNet(2, 8, 1)
    X, y = fn.make_xor()
    opt = torch.optim.SGD(net.parameters(), lr=0.1)
    losses = [fn.train_step(net, opt, X, y) for _ in range(50)]
    assert losses[-1] < losses[0]


def test_train_xor(mod):
    fn = mod("first_net")
    # 固定种子=2：XOR 有平坦区，某些初始化会卡住（教程里会把这当作"局部最优"的教学点）。
    # 用本课程规定的 TwoLayerNet(2, 8, 1) + 这个种子，能稳定收敛到 0。
    torch.manual_seed(2)
    net = fn.TwoLayerNet(2, 8, 1)
    X, y = fn.make_xor()
    losses = fn.train(net, X, y, lr=0.5, steps=3000)
    assert len(losses) == 3000
    assert losses[-1] < 0.05
    assert fn.accuracy(net, X, y) == 1.0


def test_predict_no_grad(mod):
    fn = mod("first_net")
    net = fn.TwoLayerNet(2, 4, 1)
    X = torch.randn(3, 2)
    out = fn.predict(net, X)
    assert out.requires_grad is False
    assert out.shape == (3, 1)


def test_iterate_batches_cover_all(mod):
    fn = mod("first_net")
    X = torch.arange(10).reshape(10, 1).float()
    y = torch.arange(10).reshape(10, 1).float()
    batches = list(fn.iterate_batches(X, y, batch_size=4, shuffle=False))
    assert [b[0].shape[0] for b in batches] == [4, 4, 2]
    seen = torch.cat([b[0].flatten() for b in batches])
    assert torch.equal(seen.sort().values, torch.arange(10).float())


def test_iterate_batches_shuffle_deterministic(mod):
    fn = mod("first_net")
    X = torch.arange(8).reshape(8, 1).float()
    y = X.clone()
    b1 = [b[0] for b in fn.iterate_batches(X, y, 8, shuffle=True, seed=42)]
    b2 = [b[0] for b in fn.iterate_batches(X, y, 8, shuffle=True, seed=42)]
    assert torch.equal(b1[0], b2[0])
    # 打乱后仍然包含全部样本
    assert torch.equal(b1[0].flatten().sort().values, torch.arange(8).float())

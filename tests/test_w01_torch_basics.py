"""Week 1 测试：PyTorch 启蒙。"""

import numpy as np
import torch


def test_make_tensor(mod):
    tb = mod("torch_basics")
    t = tb.make_tensor([[1, 2], [3, 4]])
    assert isinstance(t, torch.Tensor)
    assert t.dtype == torch.float32
    assert t.shape == (2, 2)
    np.testing.assert_allclose(t.numpy(), [[1, 2], [3, 4]])


def test_add(mod):
    tb = mod("torch_basics")
    a = tb.make_tensor([[1, 2], [3, 4]])
    b = tb.make_tensor([[10, 20], [30, 40]])
    np.testing.assert_allclose(tb.add(a, b).numpy(), [[11, 22], [33, 44]])


def test_matmul(mod):
    tb = mod("torch_basics")
    a = tb.make_tensor([[1, 2], [3, 4]])
    b = tb.make_tensor([[5, 6], [7, 8]])
    # 手算：[[1*5+2*7, 1*6+2*8], [3*5+4*7, 3*6+4*8]] = [[19, 22], [43, 50]]
    np.testing.assert_allclose(tb.matmul(a, b).numpy(), [[19, 22], [43, 50]])


def test_row_sums(mod):
    tb = mod("torch_basics")
    x = tb.make_tensor([[1, 2, 3], [4, 5, 6]])
    out = tb.row_sums(x)
    assert out.shape == (2,)
    np.testing.assert_allclose(out.numpy(), [6, 15])


def test_broadcast_add_row(mod):
    tb = mod("torch_basics")
    x = tb.make_tensor([[1, 2, 3], [4, 5, 6]])
    row = tb.make_tensor([10, 20, 30])
    np.testing.assert_allclose(tb.broadcast_add_row(x, row).numpy(), [[11, 22, 33], [14, 25, 36]])


def test_l2_normalize_rows(mod):
    tb = mod("torch_basics")
    x = tb.make_tensor([[3, 4], [0, 5]])
    out = tb.l2_normalize_rows(x)
    np.testing.assert_allclose(out.numpy(), [[0.6, 0.8], [0, 1]], atol=1e-6)
    # 每行长度应为 1
    np.testing.assert_allclose(out.norm(dim=-1).numpy(), [1, 1], atol=1e-6)


def test_cosine_matrix(mod):
    tb = mod("torch_basics")
    a = tb.make_tensor([[1, 0], [1, 1]])
    b = tb.make_tensor([[1, 0], [0, 1]])
    out = tb.cosine_matrix(a, b)
    assert out.shape == (2, 2)
    # cos(<(1,0),(1,0)>)=1；cos(<(1,0),(0,1)>)=0；cos(<(1,1),(1,0)>)=1/√2
    expected = np.array([[1.0, 0.0], [1 / np.sqrt(2), 1 / np.sqrt(2)]])
    np.testing.assert_allclose(out.numpy(), expected, atol=1e-6)


def test_causal_mask(mod):
    tb = mod("torch_basics")
    m = tb.causal_mask(4)
    assert m.dtype == torch.bool
    assert m.shape == (4, 4)
    # 第 i 行恰好有 i+1 个 True
    np.testing.assert_array_equal(m.sum(dim=-1).numpy(), [1, 2, 3, 4])
    assert m[0, 1].item() is False or m[0, 1].item() == False  # noqa: E712
    assert bool(m[3, 0].item()) is True


def test_sum_of_squares(mod):
    tb = mod("torch_basics")
    x = tb.make_tensor([1, -2, 3])
    assert torch.allclose(tb.sum_of_squares(x), torch.tensor(14.0))


def test_value_and_grad(mod):
    tb = mod("torch_basics")
    x = tb.make_tensor([1, -2, 3])
    v, g = tb.value_and_grad(tb.sum_of_squares, x)
    assert torch.allclose(v, torch.tensor(14.0))
    # d/dx (x^2 的和) = 2x
    np.testing.assert_allclose(g.numpy(), [2, -4, 6], atol=1e-6)


def test_value_and_grad_does_not_pollute_input(mod):
    tb = mod("torch_basics")
    x = tb.make_tensor([1, 2])
    tb.value_and_grad(tb.sum_of_squares, x)
    assert x.requires_grad is False
    assert x.grad is None


def test_gpu_available_returns_bool(mod):
    tb = mod("torch_basics")
    assert isinstance(tb.gpu_available(), bool)


def test_to_device_roundtrip(mod):
    tb = mod("torch_basics")
    x = tb.make_tensor([1, 2, 3])
    y = tb.to_device(x, "cpu")
    assert y.device.type == "cpu"
    np.testing.assert_allclose(y.numpy(), [1, 2, 3])

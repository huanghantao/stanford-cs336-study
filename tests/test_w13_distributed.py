"""Week 13 测试：all-reduce 与 mini-DDP（多进程 gloo，单机两进程）。"""

import importlib
import os
import socket
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        return s.getsockname()[1]


def _worker_all_reduce(rank, world_size, port, impl_name, out_dir):
    mod = importlib.import_module(f"{impl_name}.distributed")
    mod.init_process_group_gloo(rank, world_size, master_port=port)
    t = torch.tensor([float(rank + 1)])
    mod.all_reduce_sum(t)
    torch.save(t, os.path.join(out_dir, f"rank{rank}.pt"))
    dist.destroy_process_group()


def _worker_ddp(rank, world_size, port, impl_name, out_dir):
    mod = importlib.import_module(f"{impl_name}.distributed")
    mod.init_process_group_gloo(rank, world_size, master_port=port)
    torch.manual_seed(0)  # 两个进程同样的初始化
    model = nn.Linear(3, 1)
    ddp = mod.SimpleDDP(model)
    X = torch.full((2, 3), float(rank + 1))
    y = torch.ones(2, 1)
    loss = ((ddp(X) - y) ** 2).mean()
    loss.backward()
    ddp.sync_gradients()
    torch.save({"weight_grad": model.weight.grad, "bias_grad": model.bias.grad},
               os.path.join(out_dir, f"rank{rank}.pt"))
    dist.destroy_process_group()


def test_all_reduce_sum_two_processes(mod):
    impl = os.environ.get("IMPL", "llmlab")
    with tempfile.TemporaryDirectory() as d:
        mp.spawn(_worker_all_reduce, args=(2, _free_port(), impl, d), nprocs=2, join=True)
        t0 = torch.load(os.path.join(d, "rank0.pt"))
        t1 = torch.load(os.path.join(d, "rank1.pt"))
    assert torch.allclose(t0, torch.tensor([3.0]))  # 1 + 2
    assert torch.allclose(t1, torch.tensor([3.0]))


def test_simple_ddp_averages_gradients(mod):
    impl = os.environ.get("IMPL", "llmlab")
    with tempfile.TemporaryDirectory() as d:
        mp.spawn(_worker_ddp, args=(2, _free_port(), impl, d), nprocs=2, join=True)
        g0 = torch.load(os.path.join(d, "rank0.pt"))
        g1 = torch.load(os.path.join(d, "rank1.pt"))

    # 在本地复算期望的"平均梯度"
    torch.manual_seed(0)
    model = nn.Linear(3, 1)
    grads = []
    for r in (1.0, 2.0):
        model.zero_grad()
        X = torch.full((2, 3), r)
        loss = ((model(X) - torch.ones(2, 1)) ** 2).mean()
        loss.backward()
        grads.append((model.weight.grad.clone(), model.bias.grad.clone()))
    expected_w = (grads[0][0] + grads[1][0]) / 2
    expected_b = (grads[0][1] + grads[1][1]) / 2
    # 两个进程上同步后的梯度都应等于平均梯度
    for g in (g0, g1):
        assert torch.allclose(g["weight_grad"], expected_w, atol=1e-6)
        assert torch.allclose(g["bias_grad"], expected_b, atol=1e-6)

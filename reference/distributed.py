"""Week 13 · 分布式训练：all-reduce 与 mini-DDP（参考答案）。

对应 learning-guide/week13。在单机上用 gloo 后端起多个进程，
体验"每个进程一份模型副本、梯度靠 all-reduce 同步"的数据并行。
"""

import torch
import torch.distributed as dist
from torch import nn


def init_process_group_gloo(rank: int, world_size: int,
                            master_addr: str = "127.0.0.1", master_port: int = 29500):
    """加入进程组：每个进程用同一个地址端口、各自的 rank 报到。"""
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://{master_addr}:{master_port}",
        rank=rank,
        world_size=world_size,
    )


def all_reduce_sum(tensor: torch.Tensor) -> torch.Tensor:
    """把所有进程上这个张量的对应元素相加，每个进程都拿到和（原地修改）。"""
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return tensor


def average_gradients(model: nn.Module, world_size: int):
    """把每个参数的梯度在所有进程间求平均（数据并行的核心一步）。"""
    for p in model.parameters():
        if p.grad is not None:
            dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
            p.grad.div_(world_size)


class SimpleDDP(nn.Module):
    """迷你 DistributedDataParallel：包一层你的模型，反向后调 sync_gradients() 同步梯度。

    真实 PyTorch DDP 是在反向传播过程中用 hook 自动同步（还能和计算重叠）；
    教学版用"显式调用"让每一步都看得见。
    """

    def __init__(self, module: nn.Module):
        super().__init__()
        self.module = module
        self.world_size = dist.get_world_size() if dist.is_initialized() else 1

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)

    def sync_gradients(self):
        average_gradients(self.module, self.world_size)

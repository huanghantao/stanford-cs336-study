"""Week 13 · 分布式训练：all-reduce 与 mini-DDP（战场版）。

对应 learning-guide/week13。在单机上用 gloo 后端起多个进程，
体验"每个进程一份模型副本、梯度靠 all-reduce 同步"的数据并行。
"""

import torch
import torch.distributed as dist
from torch import nn


def init_process_group_gloo(rank: int, world_size: int,
                            master_addr: str = "127.0.0.1", master_port: int = 29500):
    """加入进程组。提示：dist.init_process_group(backend="gloo", init_method=f"tcp://{addr}:{port}", ...)。"""
    raise NotImplementedError("TODO: Week 13 —— 初始化进程组")


def all_reduce_sum(tensor: torch.Tensor) -> torch.Tensor:
    """把所有进程上这个张量的对应元素相加，每个进程都拿到和（原地修改）。

    提示：dist.all_reduce(tensor, op=dist.ReduceOp.SUM)。
    """
    raise NotImplementedError("TODO: Week 13 —— all-reduce")


def average_gradients(model: nn.Module, world_size: int):
    """把每个参数的梯度在所有进程间求平均（数据并行的核心一步）。

    提示：遍历 model.parameters()，对有 .grad 的参数先 all_reduce(SUM) 再 div_(world_size)。
    """
    raise NotImplementedError("TODO: Week 13 —— 梯度平均")


class SimpleDDP(nn.Module):
    """迷你 DistributedDataParallel：包一层你的模型，反向后调 sync_gradients() 同步梯度。

    提示：__init__ 存 module、记 world_size（dist.is_initialized() 判一下）；
    forward 直接转发给 self.module；sync_gradients 调 average_gradients。
    """

    def __init__(self, module: nn.Module):
        super().__init__()
        raise NotImplementedError("TODO: Week 13 —— SimpleDDP 初始化")

    def forward(self, *args, **kwargs):
        raise NotImplementedError("TODO: Week 13 —— SimpleDDP 前向")

    def sync_gradients(self):
        raise NotImplementedError("TODO: Week 13 —— SimpleDDP 梯度同步")

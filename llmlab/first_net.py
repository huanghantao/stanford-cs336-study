"""Week 2 · 第一个 PyTorch 神经网络：nn.Module 与训练循环（战场版：函数体待你实现）。

按 learning-guide/week02 的指示实现。随时对照 matrix-intuition Week 8 的 numpy 版：
那里你手算梯度，这里 backward() 帮你算；那里你手写 sgd_step，这里 optimizer.step()。
"""

import torch
from torch import nn


def mse_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """均方误差：所有元素 (预测-目标)² 的平均。提示：(pred - target) ** 2 然后 .mean()。"""
    raise NotImplementedError("TODO: Week 2 —— 均方误差")


class TwoLayerNet(nn.Module):
    """两层全连接网络：d_in → d_hidden →(ReLU)→ d_out。

    提示：__init__ 里放两个 nn.Linear；forward 里 x → fc1 → relu → fc2。
    别忘了 super().__init__()！
    """

    def __init__(self, d_in: int, d_hidden: int, d_out: int):
        super().__init__()
        raise NotImplementedError("TODO: Week 2 —— 搭建网络层")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("TODO: Week 2 —— 前向传播")


def train_step(net: nn.Module, optimizer: torch.optim.Optimizer,
               X: torch.Tensor, y: torch.Tensor) -> float:
    """训练循环的一步（五部曲），返回这一步的 loss 值。

    zero_grad() → forward → loss → backward() → step()
    提示：loss.item() 把 0 维张量变成 Python float。
    """
    raise NotImplementedError("TODO: Week 2 —— 训练五部曲")


def train(net: nn.Module, X: torch.Tensor, y: torch.Tensor,
          lr: float = 0.5, steps: int = 3000) -> list[float]:
    """用 SGD 训练 steps 步，返回每步的 loss 曲线。

    提示：torch.optim.SGD(net.parameters(), lr=lr)，然后循环调用 train_step。
    """
    raise NotImplementedError("TODO: Week 2 —— 训练循环")


def predict(net: nn.Module, X: torch.Tensor) -> torch.Tensor:
    """推理模式前向（不记录梯度）。提示：with torch.no_grad(): ..."""
    raise NotImplementedError("TODO: Week 2 —— 推理")


def accuracy(net: nn.Module, X: torch.Tensor, y: torch.Tensor) -> float:
    """二分类准确率：预测值 > 0.5 判 1，否则判 0，与目标比较求平均。"""
    raise NotImplementedError("TODO: Week 2 —— 准确率")


def make_xor() -> tuple[torch.Tensor, torch.Tensor]:
    """XOR 数据集：4 个样本，标签是异或（接 matrix-intuition Week 8 的大结业）。"""
    raise NotImplementedError("TODO: Week 2 —— XOR 数据集")


def iterate_batches(X: torch.Tensor, y: torch.Tensor, batch_size: int,
                    shuffle: bool = True, seed: int = 0):
    """把数据切成一批一批（生成器）：每次 yield (X_batch, y_batch)。

    提示：torch.arange(n) 造下标；shuffle 时用 torch.randperm(n, generator=g)，
    g = torch.Generator().manual_seed(seed)；最后一批不足 batch_size 也照常 yield。
    """
    raise NotImplementedError("TODO: Week 2 —— 手动 DataLoader")

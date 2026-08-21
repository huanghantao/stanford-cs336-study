"""Week 2 · 第一个 PyTorch 神经网络：nn.Module 与训练循环（参考答案）。

和 matrix-intuition Week 8 的 numpy 两层网络对照着看：
那里你手算梯度，这里 backward() 帮你算；那里你手写 sgd_step，这里 optimizer.step()。
"""

import torch
from torch import nn


def mse_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """均方误差：所有元素 (预测-目标)² 的平均。"""
    return ((pred - target) ** 2).mean()


class TwoLayerNet(nn.Module):
    """两层全连接网络：d_in → d_hidden →(ReLU)→ d_out。

    与 matrix-intuition Week 8 手写版的对应关系：
        self.fc1.weight ≈ W1（但注意 PyTorch 存的是 (d_out, d_in)，前向里是 x @ W.T）
        self.fc1.bias   ≈ b1
    """

    def __init__(self, d_in: int, d_hidden: int, d_out: int):
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_hidden)
        self.fc2 = nn.Linear(d_hidden, d_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.relu(self.fc1(x)))


def train_step(net: nn.Module, optimizer: torch.optim.Optimizer,
               X: torch.Tensor, y: torch.Tensor) -> float:
    """训练循环的一步（五部曲），返回这一步的 loss 值。

    zero_grad() → forward → loss → backward() → step()
    """
    optimizer.zero_grad()          # 1. 清掉上一步的梯度（PyTorch 默认累加）
    pred = net(X)                  # 2. 前向
    loss = mse_loss(pred, y)       # 3. 算损失
    loss.backward()                # 4. 反向传播，梯度写进每个参数的 .grad
    optimizer.step()               # 5. 优化器按梯度更新参数
    return loss.item()


def train(net: nn.Module, X: torch.Tensor, y: torch.Tensor,
          lr: float = 0.5, steps: int = 3000) -> list[float]:
    """用 SGD 训练 steps 步，返回每步的 loss 曲线。"""
    optimizer = torch.optim.SGD(net.parameters(), lr=lr)
    losses = []
    for _ in range(steps):
        losses.append(train_step(net, optimizer, X, y))
    return losses


def predict(net: nn.Module, X: torch.Tensor) -> torch.Tensor:
    """推理模式前向（不记录梯度）。"""
    with torch.no_grad():
        return net(X)


def accuracy(net: nn.Module, X: torch.Tensor, y: torch.Tensor) -> float:
    """二分类准确率：预测值四舍五入到 0/1 后与目标比较。"""
    pred = (predict(net, X) > 0.5).float()
    return (pred == y).float().mean().item()


def make_xor() -> tuple[torch.Tensor, torch.Tensor]:
    """XOR 数据集：4 个样本，标签是异或（接 matrix-intuition Week 8 的大结业）。"""
    X = torch.tensor([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
    y = torch.tensor([[0.], [1.], [1.], [0.]])
    return X, y


def iterate_batches(X: torch.Tensor, y: torch.Tensor, batch_size: int,
                    shuffle: bool = True, seed: int = 0):
    """把数据切成一批一批（生成器）：每次 yield (X_batch, y_batch)。

    这就是 DataLoader 的"手动挡"版本：打乱下标 → 按 batch_size 切片。
    """
    n = X.shape[0]
    idx = torch.arange(n)
    if shuffle:
        g = torch.Generator().manual_seed(seed)
        idx = idx[torch.randperm(n, generator=g)]
    for start in range(0, n, batch_size):
        batch_idx = idx[start:start + batch_size]
        yield X[batch_idx], y[batch_idx]

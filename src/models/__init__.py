# src/models/__init__.py
import torch
import torch.nn as nn
from .preactresnet import PreActResNet18

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2471, 0.2435, 0.2616)


class NormalizedModel(nn.Module):
    """在模型前向传播前执行 CIFAR-10 标准化，便于 PGD 与 AutoAttack 直接在 [0, 1] 空间攻击。"""

    def __init__(self, model: nn.Module, mean=CIFAR10_MEAN, std=CIFAR10_STD):
        super().__init__()
        self.model = model
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model((x - self.mean) / self.std)


__all__ = ["PreActResNet18", "NormalizedModel", "CIFAR10_MEAN", "CIFAR10_STD"]
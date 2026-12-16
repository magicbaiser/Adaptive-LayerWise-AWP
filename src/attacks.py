# src/attacks.py
import torch
import torch.nn as nn
import torch.nn.functional as F


def attack_pgd(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    epsilon: float = 8.0 / 255.0,
    alpha: float = 2.0 / 255.0,
    attack_iters: int = 10,
    restarts: int = 1,
    lower_limit: float = 0.0,
    upper_limit: float = 1.0,
) -> torch.Tensor:
    """
    白盒非定向 L_inf PGD 攻击（在 [0, 1] 像素空间执行）。
    返回最优扰动张量 max_delta（已 detach），对抗样本为 clamp(x + max_delta, 0, 1)。
    """
    was_training = model.training
    model.eval()

    max_loss = torch.full((y.size(0),), -float("inf"), device=x.device)
    max_delta = torch.zeros_like(x)

    for _ in range(restarts):
        delta = torch.empty_like(x).uniform_(-epsilon, epsilon)
        delta = torch.clamp(x + delta, lower_limit, upper_limit) - x
        delta.requires_grad_(True)

        for _ in range(attack_iters):
            logits = model(x + delta)
            loss = F.cross_entropy(logits, y)
            grad = torch.autograd.grad(loss, delta, only_inputs=True)[0]

            with torch.no_grad():
                delta.data = torch.clamp(delta.data + alpha * grad.sign(), -epsilon, epsilon)
                delta.data = torch.clamp(x + delta.data, lower_limit, upper_limit) - x

        with torch.no_grad():
            all_loss = F.cross_entropy(model(x + delta), y, reduction="none")
            better = all_loss >= max_loss
            max_delta[better] = delta.detach()[better]
            max_loss = torch.where(better, all_loss, max_loss)

    if was_training:
        model.train()

    return max_delta
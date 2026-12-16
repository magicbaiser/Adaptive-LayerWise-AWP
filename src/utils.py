# src/utils.py
import csv
import os
import random
from typing import Dict, List
import numpy as np
import torch
import torch.nn as nn

STAGE_NAMES = ("layer1", "layer2", "layer3", "layer4")


def set_seed(seed: int) -> None:
    """全局固定随机种子，确保实验可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class CSVLogger:
    """按行追加写入结构化 CSV，方便随时中断恢复与后续绘图。"""

    def __init__(self, filepath: str, fieldnames: List[str]):
        self.filepath = filepath
        self.fieldnames = fieldnames
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        if not os.path.exists(filepath):
            with open(filepath, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()

    def log(self, row: Dict) -> None:
        with open(self.filepath, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.fieldnames)
            writer.writerow(row)


@torch.no_grad()
def compute_stage_norms(model: nn.Module) -> Dict[str, float]:
    """
    统计 layer1~layer4 四个残差块中参与 AWP 的卷积权重（ndim > 1 且含 'weight'）
    的 L2 权重范数与梯度范数，用于记录分层诊断日志。
    """
    stats = {}
    for stage in STAGE_NAMES:
        w_sq, g_sq = 0.0, 0.0
        for name, param in model.named_parameters():
            if stage in name and "weight" in name and param.ndim > 1:
                w_sq += param.detach().float().pow(2).sum().item()
                if param.grad is not None:
                    g_sq += param.grad.detach().float().pow(2).sum().item()
        stats[f"{stage}_weight_norm"] = float(np.sqrt(w_sq))
        stats[f"{stage}_grad_norm"] = float(np.sqrt(g_sq))
    return stats
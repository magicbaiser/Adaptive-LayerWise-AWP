# src/awp.py
import math
from collections import OrderedDict
from typing import Dict, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

from .utils import STAGE_NAMES, compute_stage_norms

EPS = 1e-20


def _get_stage_name(param_name: str) -> Optional[str]:
    for stage in STAGE_NAMES:
        if stage in param_name:
            return stage
    return None


def diff_in_weights(model: nn.Module, proxy: nn.Module) -> OrderedDict:
    """
    对齐原仓库 utils_awp.py：仅对维数 > 1 且参数名包含 'weight' 的参数
    计算相对权重范数归一化后的扰动方向。
    """
    diff_dict = OrderedDict()
    model_sd = model.state_dict()
    proxy_sd = proxy.state_dict()
    for (old_k, old_w), (_, new_w) in zip(model_sd.items(), proxy_sd.items()):
        if old_w.ndim <= 1 or "weight" not in old_k:
            continue
        diff_w = new_w - old_w
        diff_dict[old_k] = old_w.norm() / (diff_w.norm() + EPS) * diff_w
    return diff_dict


class AdvWeightPerturb:
    """
    统一 AWP 引擎，支持以下基线模式：
      - 'standard': 全网络所有可扰动权重施加统一 gamma（对应 Standard AWP）
      - 'rat_wp':   仅对 layer3 与 layer4 施加固定 gamma（对应原论文 RAT_WP）
      - 'uniform':  对 layer1~layer4 施加统一 gamma / sqrt(2)，保持四层系数平方和为 2 * gamma^2
    """

    def __init__(
        self,
        model: nn.Module,
        proxy: nn.Module,
        proxy_optim: torch.optim.Optimizer,
        gamma: float = 0.01,
        mode: str = "standard",
    ):
        if mode not in ("standard", "rat_wp", "uniform", "adaptive"):
            raise ValueError(f"Unsupported AWP mode: {mode}")
        self.model = model
        self.proxy = proxy
        self.proxy_optim = proxy_optim
        self.gamma = gamma
        self.mode = mode
        self._last_stage_gammas: Dict[str, float] = self._init_stage_gammas()

    def _init_stage_gammas(self) -> Dict[str, float]:
        if self.mode == "standard":
            return {s: self.gamma for s in STAGE_NAMES}
        if self.mode == "rat_wp":
            return {s: (self.gamma if s in ("layer3", "layer4") else 0.0) for s in STAGE_NAMES}
        if self.mode == "uniform":
            g = self.gamma / math.sqrt(2.0)
            return {s: g for s in STAGE_NAMES}
        # adaptive 默认从等预算均匀分布初始化
        g = self.gamma / math.sqrt(2.0)
        return {s: g for s in STAGE_NAMES}

    def get_stage_gammas(self) -> Dict[str, float]:
        """返回最近一次 calc_awp 使用的 layer1~layer4 扰动系数，供日志记录。"""
        return dict(self._last_stage_gammas)

    def _compute_stage_gammas_after_backward(self, epoch: int) -> Dict[str, float]:
        """
        钩子方法：在 proxy 完成反向传播、执行 step() 之前调用。
        基线模式直接返回静态系数；AdaptiveAWP 子类重写此方法读取 proxy 梯度并更新动态系数。
        """
        return self._last_stage_gammas

    def _scale_diff(self, raw_diff: OrderedDict, stage_gammas: Dict[str, float]) -> OrderedDict:
        scaled = OrderedDict()
        for name, tensor in raw_diff.items():
            stage = _get_stage_name(name)
            if self.mode == "standard":
                scaled[name] = self.gamma * tensor
            else:
                # rat_wp / uniform / adaptive 仅在对应残差层施加扰动（stem 和分类头不扰动）
                if stage is not None and stage_gammas.get(stage, 0.0) > 0.0:
                    scaled[name] = stage_gammas[stage] * tensor
        return scaled

    def calc_awp(self, inputs_adv: torch.Tensor, targets: torch.Tensor, epoch: int = 0) -> OrderedDict:
        self.proxy.load_state_dict(self.model.state_dict())
        self.proxy.train()

        loss = -F.cross_entropy(self.proxy(inputs_adv), targets)
        self.proxy_optim.zero_grad()
        loss.backward()

        # 允许子类在梯度就绪后计算敏感度与各层动态 gamma
        stage_gammas = self._compute_stage_gammas_after_backward(epoch=epoch)
        self._last_stage_gammas = stage_gammas

        self.proxy_optim.step()

        raw_diff = diff_in_weights(self.model, self.proxy)
        return self._scale_diff(raw_diff, stage_gammas)

    @torch.no_grad()
    def perturb(self, awp_diff: OrderedDict) -> None:
        for name, param in self.model.named_parameters():
            if name in awp_diff:
                param.add_(awp_diff[name])

    @torch.no_grad()
    def restore(self, awp_diff: OrderedDict) -> None:
        for name, param in self.model.named_parameters():
            if name in awp_diff:
                param.sub_(awp_diff[name])


class AdaptiveAWP(AdvWeightPerturb):
    """按代理模型各残差阶段的相对梯度敏感度分配固定的系数平方和。"""

    # 相对均值的倒数对称截断，限制弱信号与异常峰值。截断后再归一化。
    _MIN_RELATIVE = 1.0 / 3.0
    _MAX_RELATIVE = 3.0

    def __init__(
        self,
        model: nn.Module,
        proxy: nn.Module,
        proxy_optim: torch.optim.Optimizer,
        gamma: float = 0.01,
        ema_beta: float = 0.9,
        start_epoch: int = 0,
        disable_ema: bool = False,
    ):
        super().__init__(model=model, proxy=proxy, proxy_optim=proxy_optim, gamma=gamma, mode="adaptive")
        if not math.isfinite(gamma) or gamma < 0:
            raise ValueError("gamma must be finite and non-negative")
        if not 0.0 <= ema_beta < 1.0:
            raise ValueError("ema_beta must be in [0, 1)")
        if start_epoch < 0:
            raise ValueError("start_epoch must be non-negative")
        self.ema_beta = ema_beta
        self.start_epoch = start_epoch
        self.disable_ema = disable_ema
        self.ema_scores: Dict[str, float] = {}

    @torch.no_grad()
    def _compute_stage_gammas_after_backward(self, epoch: int) -> Dict[str, float]:
        """在 proxy.step() 前读取本批梯度，按 L2 预算分配四个系数。"""
        if epoch < self.start_epoch:
            return self._init_stage_gammas()

        # 按阶段合并所有可扰动权重，再取范数比。用 proxy 而非主模型的梯度。
        norms = compute_stage_norms(self.proxy)
        scores = {
            stage: norms[f"{stage}_grad_norm"] / (norms[f"{stage}_weight_norm"] + 1e-12)
            for stage in STAGE_NAMES
        }
        if not all(math.isfinite(score) for score in scores.values()):
            # 不把异常值写入后续批次的 EMA。
            return self._init_stage_gammas()

        if not self.disable_ema:
            if self.ema_scores:
                beta = self.ema_beta
                scores = {
                    stage: beta * self.ema_scores[stage] + (1.0 - beta) * score
                    for stage, score in scores.items()
                }
            self.ema_scores = scores

        mean = math.fsum(scores.values()) / len(STAGE_NAMES)
        if mean == 0.0:
            return self._init_stage_gammas()

        relative = {
            stage: min(self._MAX_RELATIVE, max(self._MIN_RELATIVE, score / mean))
            for stage, score in scores.items()
        }
        # 系数向量与 RAT_WP、uniform_awp 等预算，与敏感度的绝对尺度无关。
        scale = self.gamma * math.sqrt(2.0) / math.hypot(*relative.values())
        return {stage: scale * value for stage, value in relative.items()}

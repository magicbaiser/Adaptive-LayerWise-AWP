# main.py
import argparse
import json
import os
import time
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.attacks import attack_pgd
from src.awp import AdaptiveAWP, AdvWeightPerturb
from src.data import get_cifar10_loaders
from src.models import NormalizedModel, PreActResNet18
from src.utils import CSVLogger, STAGE_NAMES, compute_stage_norms, set_seed


def get_args():
    parser = argparse.ArgumentParser(description="Layer-Wise AWP Adversarial Training on CIFAR-10")
    parser.add_argument(
        "--method",
        type=str,
        default="at",
        choices=["at", "awp", "rat_wp", "uniform_awp", "adaptive_awp"],
        help="训练方法选择",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--eval-batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=4)

    # 优化器与学习率调度（对齐原论文分段衰减）
    parser.add_argument("--lr-max", type=float, default=0.1)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=5e-4)

    # 攻击超参（像素空间 [0, 255] 输入，代码内除 255）
    parser.add_argument("--epsilon", type=float, default=8.0)
    parser.add_argument("--pgd-alpha", type=float, default=2.0)
    parser.add_argument("--attack-iters", type=int, default=10)
    parser.add_argument("--attack-iters-val", type=int, default=20)

    # AWP 与自适应 AWP 超参
    parser.add_argument("--awp-gamma", type=float, default=0.01)
    parser.add_argument("--awp-warmup", type=int, default=0)
    parser.add_argument("--ema-beta", type=float, default=0.9)
    parser.add_argument("--adaptive-start-epoch", type=int, default=0)
    parser.add_argument("--disable-ema", action="store_true")

    # 路径设置
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--split-path", type=str, default="./splits/cifar10_split.json")
    parser.add_argument("--output-dir", type=str, default="./outputs")
    parser.add_argument("--exp-name", type=str, default="")
    return parser.parse_args()


def lr_schedule(t: float, epochs: int, lr_max: float) -> float:
    ratio = t / float(epochs)
    if ratio < 0.5:
        return lr_max
    elif ratio < 0.75:
        return lr_max / 10.0
    return lr_max / 100.0


def evaluate_val(
    model: nn.Module,
    val_loader,
    device: torch.device,
    epsilon: float,
    alpha: float,
    attack_iters: int,
) -> Dict[str, float]:
    model.eval()
    nat_correct, rob_correct, total = 0, 0, 0
    nat_loss_sum, rob_loss_sum = 0.0, 0.0

    for x, y in val_loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)

        with torch.no_grad():
            nat_logits = model(x)
            nat_loss = F.cross_entropy(nat_logits, y, reduction="sum")
            nat_loss_sum += nat_loss.item()
            nat_correct += (nat_logits.argmax(dim=1) == y).sum().item()

        delta = attack_pgd(
            model, x, y, epsilon=epsilon, alpha=alpha, attack_iters=attack_iters, restarts=1
        )
        x_adv = torch.clamp(x + delta, 0.0, 1.0)

        with torch.no_grad():
            rob_logits = model(x_adv)
            rob_loss = F.cross_entropy(rob_logits, y, reduction="sum")
            rob_loss_sum += rob_loss.item()
            rob_correct += (rob_logits.argmax(dim=1) == y).sum().item()

        total += y.size(0)

    return {
        "val_nat_loss": nat_loss_sum / total,
        "val_nat_acc": 100.0 * nat_correct / total,
        "val_pgd20_loss": rob_loss_sum / total,
        "val_pgd20_acc": 100.0 * rob_correct / total,
    }


def build_awp(args, model: nn.Module, device: torch.device):
    if args.method == "at":
        return None
    proxy = NormalizedModel(PreActResNet18()).to(device)
    proxy_opt = torch.optim.SGD(proxy.parameters(), lr=0.01)

    if args.method == "adaptive_awp":
        return AdaptiveAWP(
            model=model,
            proxy=proxy,
            proxy_optim=proxy_opt,
            gamma=args.awp_gamma,
            ema_beta=args.ema_beta,
            start_epoch=args.adaptive_start_epoch,
            disable_ema=args.disable_ema,
        )

    mode_map = {
        "awp": "standard",
        "rat_wp": "rat_wp",
        "uniform_awp": "uniform",
    }
    return AdvWeightPerturb(
        model=model,
        proxy=proxy,
        proxy_optim=proxy_opt,
        gamma=args.awp_gamma,
        mode=mode_map[args.method],
    )


def main():
    args = get_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    exp_name = args.exp_name or f"{args.method}_seed{args.seed}"
    save_dir = os.path.join(args.output_dir, exp_name)
    os.makedirs(save_dir, exist_ok=True)

    with open(os.path.join(save_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2, ensure_ascii=False)

    # 严格物理隔离：训练阶段绝不加载测试集
    train_loader, val_loader = get_cifar10_loaders(
        data_dir=args.data_dir,
        split_path=args.split_path,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
        include_test=False,
    )

    model = NormalizedModel(PreActResNet18()).to(device)
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=args.lr_max,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
    )
    awp_adversary = build_awp(args, model, device)

    epsilon = args.epsilon / 255.0
    alpha = args.pgd_alpha / 255.0

    metrics_logger = CSVLogger(
        os.path.join(save_dir, "metrics.csv"),
        fieldnames=[
            "epoch",
            "lr",
            "train_time",
            "val_time",
            "train_rob_loss",
            "train_rob_acc",
            "val_nat_loss",
            "val_nat_acc",
            "val_pgd20_loss",
            "val_pgd20_acc",
        ],
    )
    layer_fields = ["epoch"]
    for s in STAGE_NAMES:
        layer_fields.extend([f"{s}_weight_norm", f"{s}_grad_norm", f"{s}_gamma"])
    layer_logger = CSVLogger(os.path.join(save_dir, "layer_stats.csv"), fieldnames=layer_fields)

    best_val_pgd20_acc = -1.0
    num_batches = len(train_loader)
    print(f"[Start] exp={exp_name} | method={args.method} | seed={args.seed} | device={device}")

    for epoch in range(args.epochs):
        t0 = time.time()
        model.train()

        train_rob_loss_sum, train_rob_correct, train_total = 0.0, 0, 0
        stage_accum = {k: 0.0 for k in layer_fields if k != "epoch"}

        for i, (x, y) in enumerate(train_loader):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)

            lr = lr_schedule(epoch + (i + 1) / num_batches, args.epochs, args.lr_max)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            # 内层 PGD-10 生成对抗样本（attack_pgd 内部自动切 eval 并恢复 train）
            delta = attack_pgd(
                model, x, y, epsilon=epsilon, alpha=alpha, attack_iters=args.attack_iters, restarts=1
            )
            x_adv = torch.clamp(x + delta, 0.0, 1.0)

            model.train()
            use_awp = awp_adversary is not None and epoch >= args.awp_warmup
            if use_awp:
                awp_diff = awp_adversary.calc_awp(inputs_adv=x_adv, targets=y, epoch=epoch)
                awp_adversary.perturb(awp_diff)

            logits = model(x_adv)
            loss = F.cross_entropy(logits, y)

            optimizer.zero_grad()
            loss.backward()

            # 统计本步 layer1~layer4 的权重与梯度范数
            norms = compute_stage_norms(model.model)
            gammas = (
                awp_adversary.get_stage_gammas()
                if use_awp
                else {s: 0.0 for s in STAGE_NAMES}
            )
            for s in STAGE_NAMES:
                stage_accum[f"{s}_weight_norm"] += norms[f"{s}_weight_norm"]
                stage_accum[f"{s}_grad_norm"] += norms[f"{s}_grad_norm"]
                stage_accum[f"{s}_gamma"] += gammas[s]

            optimizer.step()

            if use_awp:
                awp_adversary.restore(awp_diff)

            train_rob_loss_sum += loss.item() * y.size(0)
            train_rob_correct += (logits.detach().argmax(dim=1) == y).sum().item()
            train_total += y.size(0)

        train_time = time.time() - t0
        t1 = time.time()

        val_metrics = evaluate_val(
            model=model,
            val_loader=val_loader,
            device=device,
            epsilon=epsilon,
            alpha=alpha,
            attack_iters=args.attack_iters_val,
        )
        val_time = time.time() - t1

        train_rob_loss = train_rob_loss_sum / train_total
        train_rob_acc = 100.0 * train_rob_correct / train_total

        metrics_logger.log(
            {
                "epoch": epoch + 1,
                "lr": lr,
                "train_time": round(train_time, 2),
                "val_time": round(val_time, 2),
                "train_rob_loss": round(train_rob_loss, 5),
                "train_rob_acc": round(train_rob_acc, 3),
                "val_nat_loss": round(val_metrics["val_nat_loss"], 5),
                "val_nat_acc": round(val_metrics["val_nat_acc"], 3),
                "val_pgd20_loss": round(val_metrics["val_pgd20_loss"], 5),
                "val_pgd20_acc": round(val_metrics["val_pgd20_acc"], 3),
            }
        )

        layer_row = {"epoch": epoch + 1}
        for k, v in stage_accum.items():
            layer_row[k] = round(v / num_batches, 6)
        layer_logger.log(layer_row)

        ckpt_payload = {
            "state_dict": model.model.state_dict(),
            "epoch": epoch + 1,
            "val_nat_acc": val_metrics["val_nat_acc"],
            "val_pgd20_acc": val_metrics["val_pgd20_acc"],
            "args": vars(args),
        }
        if val_metrics["val_pgd20_acc"] > best_val_pgd20_acc:
            best_val_pgd20_acc = val_metrics["val_pgd20_acc"]
            torch.save(ckpt_payload, os.path.join(save_dir, "best.pth"))

        if epoch + 1 == args.epochs:
            torch.save(ckpt_payload, os.path.join(save_dir, "last.pth"))

        print(
            f"Epoch {epoch + 1:03d}/{args.epochs} | LR {lr:.4f} | "
            f"Time {train_time:.1f}s+{val_time:.1f}s | "
            f"TrainRob {train_rob_acc:5.2f}% | "
            f"ValNat {val_metrics['val_nat_acc']:5.2f}% | "
            f"ValPGD20 {val_metrics['val_pgd20_acc']:5.2f}% (Best {best_val_pgd20_acc:5.2f}%)",
            flush=True,
        )


if __name__ == "__main__":
    main()
# eval.py
import argparse
import json
import os
import time
from typing import Dict, Tuple

import torch
from torch.utils.data import DataLoader, TensorDataset

from src.attacks import attack_pgd
from src.data import get_cifar10_loaders
from src.models import NormalizedModel, PreActResNet18
from src.utils import CSVLogger, set_seed


def get_args():
    parser = argparse.ArgumentParser(description="在 CIFAR-10 官方测试集上执行 PGD-20 与 AutoAttack 强攻击评测")
    parser.add_argument("--exp-dir", type=str, required=True, help="实验输出目录，如 outputs/rat_wp_seed0")
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--split-path", type=str, default="./splits/cifar10_split.json")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--epsilon", type=float, default=8.0)
    parser.add_argument("--pgd-alpha", type=float, default=2.0)
    parser.add_argument("--pgd-iters", type=int, default=20)
    parser.add_argument("--aa-version", type=str, default="standard", choices=["standard", "plus", "rand"])
    parser.add_argument("--skip-aa", action="store_true", help="仅跑 Natural 与 PGD-20，跳过 AutoAttack")
    parser.add_argument("--n-examples", type=int, default=-1, help="评测样本数，-1 表示全量 10000 张，调试可设为 100")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--summary-csv", type=str, default="./outputs/eval_summary.csv")
    return parser.parse_args()


def _load_checkpoint(ckpt_path: str, device: torch.device) -> Dict:
    try:
        return torch.load(ckpt_path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(ckpt_path, map_location=device)


def build_model_from_ckpt(ckpt_path: str, device: torch.device) -> Tuple[NormalizedModel, Dict]:
    ckpt = _load_checkpoint(ckpt_path, device)
    raw_model = PreActResNet18()
    raw_model.load_state_dict(ckpt["state_dict"])
    model = NormalizedModel(raw_model).to(device)
    model.eval()
    return model, ckpt


def collect_test_tensors(test_loader, n_examples: int) -> Tuple[torch.Tensor, torch.Tensor]:
    xs, ys = [], []
    collected = 0
    for x, y in test_loader:
        xs.append(x)
        ys.append(y)
        collected += y.size(0)
        if n_examples > 0 and collected >= n_examples:
            break
    x_all = torch.cat(xs, dim=0)
    y_all = torch.cat(ys, dim=0)
    if n_examples > 0:
        x_all = x_all[:n_examples]
        y_all = y_all[:n_examples]
    return x_all, y_all


@torch.no_grad()
def evaluate_accuracy(model: torch.nn.Module, x_all: torch.Tensor, y_all: torch.Tensor, batch_size: int, device: torch.device) -> float:
    loader = DataLoader(TensorDataset(x_all, y_all), batch_size=batch_size, shuffle=False)
    correct, total = 0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        preds = model(x).argmax(dim=1)
        correct += (preds == y).sum().item()
        total += y.size(0)
    return 100.0 * correct / total


def evaluate_checkpoint(
    ckpt_path: str,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    args,
    device: torch.device,
) -> Dict[str, float]:
    model, ckpt = build_model_from_ckpt(ckpt_path, device)
    epsilon = args.epsilon / 255.0
    alpha = args.pgd_alpha / 255.0

    # 1. Natural Accuracy
    nat_acc = evaluate_accuracy(model, x_test, y_test, args.batch_size, device)

    # 2. PGD-20 Accuracy
    loader = DataLoader(TensorDataset(x_test, y_test), batch_size=args.batch_size, shuffle=False)
    pgd_correct, total = 0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        delta = attack_pgd(model, x, y, epsilon=epsilon, alpha=alpha, attack_iters=args.pgd_iters, restarts=1)
        x_adv = torch.clamp(x + delta, 0.0, 1.0)
        with torch.no_grad():
            pgd_correct += (model(x_adv).argmax(dim=1) == y).sum().item()
        total += y.size(0)
    pgd20_acc = 100.0 * pgd_correct / total

    # 3. AutoAttack Accuracy
    aa_acc = -1.0
    if not args.skip_aa:
        from autoattack import AutoAttack

        adversary = AutoAttack(
            model,
            norm="Linf",
            eps=epsilon,
            version=args.aa_version,
            device=device,
            verbose=False,
        )
        x_adv_aa = adversary.run_standard_evaluation(x_test, y_test, bs=args.batch_size)
        aa_acc = evaluate_accuracy(model, x_adv_aa, y_test, args.batch_size, device)

    return {
        "epoch": int(ckpt.get("epoch", -1)),
        "nat_acc": round(nat_acc, 3),
        "pgd20_acc": round(pgd20_acc, 3),
        "aa_acc": round(aa_acc, 3),
    }


def main():
    args = get_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 仅在独立评测脚本中加载官方 10,000 张测试集
    _, _, test_loader = get_cifar10_loaders(
        data_dir=args.data_dir,
        split_path=args.split_path,
        eval_batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
        include_test=True,
    )
    x_test, y_test = collect_test_tensors(test_loader, args.n_examples)
    n_eval = y_test.size(0)

    exp_name = os.path.basename(os.path.normpath(args.exp_dir))
    cfg_path = os.path.join(args.exp_dir, "config.json")
    cfg = {}
    if os.path.exists(cfg_path):
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)

    best_path = os.path.join(args.exp_dir, "best.pth")
    last_path = os.path.join(args.exp_dir, "last.pth")
    assert os.path.exists(best_path) and os.path.exists(last_path), f"缺少 best.pth 或 last.pth: {args.exp_dir}"

    t0 = time.time()
    print(f"[Eval] exp={exp_name} | n_examples={n_eval} | device={device}")
    best_res = evaluate_checkpoint(best_path, x_test, y_test, args, device)
    print(
        f"  Best (ep {best_res['epoch']:03d}) | Nat {best_res['nat_acc']:5.2f}% | "
        f"PGD-20 {best_res['pgd20_acc']:5.2f}% | AA {best_res['aa_acc']:5.2f}%"
    )

    last_res = evaluate_checkpoint(last_path, x_test, y_test, args, device)
    print(
        f"  Last (ep {last_res['epoch']:03d}) | Nat {last_res['nat_acc']:5.2f}% | "
        f"PGD-20 {last_res['pgd20_acc']:5.2f}% | AA {last_res['aa_acc']:5.2f}%"
    )

    row = {
        "exp_name": exp_name,
        "method": cfg.get("method", "unknown"),
        "seed": cfg.get("seed", -1),
        "n_examples": n_eval,
        "best_epoch": best_res["epoch"],
        "best_nat_acc": best_res["nat_acc"],
        "last_nat_acc": last_res["nat_acc"],
        "diff_nat_acc": round(best_res["nat_acc"] - last_res["nat_acc"], 3),
        "best_pgd20_acc": best_res["pgd20_acc"],
        "last_pgd20_acc": last_res["pgd20_acc"],
        "diff_pgd20_acc": round(best_res["pgd20_acc"] - last_res["pgd20_acc"], 3),
        "best_aa_acc": best_res["aa_acc"],
        "last_aa_acc": last_res["aa_acc"],
        "diff_aa_acc": round(best_res["aa_acc"] - last_res["aa_acc"], 3) if not args.skip_aa else -1.0,
        "eval_time_s": round(time.time() - t0, 1),
    }

    # 同时写入实验目录独立结果与全局汇总 CSV
    with open(os.path.join(args.exp_dir, "eval_results.json"), "w", encoding="utf-8") as f:
        json.dump(row, f, indent=2, ensure_ascii=False)

    logger = CSVLogger(args.summary_csv, fieldnames=list(row.keys()))
    logger.log(row)
    print(
        f"  Diff (Best-Last) | PGD-20 {row['diff_pgd20_acc']:+.2f}% | "
        f"AA {row['diff_aa_acc']:+.2f}% | 耗时 {row['eval_time_s']}s"
    )


if __name__ == "__main__":
    main()
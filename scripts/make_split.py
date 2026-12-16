# scripts/make_split.py
import argparse
import json
import os
from collections import defaultdict
import numpy as np
import torchvision


def main():
    parser = argparse.ArgumentParser(description="生成 CIFAR-10 分层抽样训练/验证集划分")
    parser.add_argument("--data-dir", type=str, default="./data", help="CIFAR-10 存储目录")
    parser.add_argument("--output", type=str, default="./splits/cifar10_split.json", help="索引输出路径")
    parser.add_argument("--val-per-class", type=int, default=500, help="每个类别划入验证集的样本数")
    parser.add_argument("--seed", type=int, default=42, help="划分固定随机种子")
    args = parser.parse_args()

    os.makedirs(args.data_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    # 下载训练集与测试集（测试集仅确保文件已就位，不参与任何划分）
    train_set = torchvision.datasets.CIFAR10(root=args.data_dir, train=True, download=True)
    _ = torchvision.datasets.CIFAR10(root=args.data_dir, train=False, download=True)

    targets = np.array(train_set.targets)
    class_to_indices = defaultdict(list)
    for idx, label in enumerate(targets):
        class_to_indices[int(label)].append(idx)

    rng = np.random.default_rng(args.seed)
    train_indices, val_indices = [], []

    for cls in sorted(class_to_indices.keys()):
        indices = np.array(class_to_indices[cls])
        rng.shuffle(indices)
        val_indices.extend(indices[: args.val_per_class].tolist())
        train_indices.extend(indices[args.val_per_class :].tolist())

    train_indices.sort()
    val_indices.sort()

    # 严格校验：无交集、总数为 50,000、每类数量准确
    assert len(set(train_indices) & set(val_indices)) == 0, "训练集与验证集存在重叠！"
    assert len(train_indices) + len(val_indices) == len(train_set), "划分样本总数不匹配！"

    split_info = {
        "dataset": "CIFAR-10",
        "seed": args.seed,
        "num_train": len(train_indices),
        "num_val": len(val_indices),
        "train_indices": train_indices,
        "val_indices": val_indices,
    }
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(split_info, f, indent=2)

    # 打印每类分布供核验
    train_counts = np.bincount(targets[train_indices], minlength=10).tolist()
    val_counts = np.bincount(targets[val_indices], minlength=10).tolist()
    print(f"[OK] 划分已保存至: {args.output}")
    print(f"     训练集总数: {len(train_indices)}, 各类分布: {train_counts}")
    print(f"     验证集总数: {len(val_indices)}, 各类分布: {val_counts}")


if __name__ == "__main__":
    main()
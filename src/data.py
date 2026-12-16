# src/data.py
import json
import random
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
import torchvision
import torchvision.transforms as T


def _seed_worker(worker_id: int):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def get_cifar10_loaders(
    data_dir: str = "./data",
    split_path: str = "./splits/cifar10_split.json",
    batch_size: int = 128,
    eval_batch_size: int = 256,
    num_workers: int = 4,
    seed: int = 0,
    include_test: bool = False,
):
    """
    加载物理隔离的 CIFAR-10 数据集。
    训练阶段默认 include_test=False，避免测试集进入训练流程；
    仅在最终 eval.py 中显式传 include_test=True。
    """
    with open(split_path, "r", encoding="utf-8") as f:
        split = json.load(f)

    # 与原仓库 pad(4, mode='reflect') + Crop(32, 32) + FlipLR() 保持一致
    train_transform = T.Compose([
        T.RandomCrop(32, padding=4, padding_mode="reflect"),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
    ])
    eval_transform = T.Compose([
        T.ToTensor(),
    ])

    train_base = torchvision.datasets.CIFAR10(
        root=data_dir, train=True, download=False, transform=train_transform
    )
    val_base = torchvision.datasets.CIFAR10(
        root=data_dir, train=True, download=False, transform=eval_transform
    )

    train_set = Subset(train_base, split["train_indices"])
    val_set = Subset(val_base, split["val_indices"])

    g = torch.Generator()
    g.manual_seed(seed)

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        worker_init_fn=_seed_worker,
        generator=g,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    if not include_test:
        return train_loader, val_loader

    test_set = torchvision.datasets.CIFAR10(
        root=data_dir, train=False, download=False, transform=eval_transform
    )
    test_loader = DataLoader(
        test_set,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    return train_loader, val_loader, test_loader
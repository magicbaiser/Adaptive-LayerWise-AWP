# Layer-Wise Adaptive Adversarial Weight Perturbation (CIFAR-10)

基于 PreActResNet-18 与 CIFAR-10 数据集，复现 PGD-AT、Standard AWP、$\text{RAT}_{\text{WP}}$ 及等预算均匀 AWP 基线，并实现基于层间梯度敏感度的自适应对抗权重扰动方法。

## 环境与数据

在仓库根目录执行以下命令。已在 Linux、Python 3.11、PyTorch 2.5.1 + CUDA 11.8 上验证。安装需要 Git，AutoAttack 使用官方仓库的固定版本。

```bash
python -m pip install -r requirements.txt
python -c "from torchvision.datasets import CIFAR10; CIFAR10(root='data', train=True, download=True)"
python -m unittest discover -s tests -v
```

所有方法共用已提交的 `splits/cifar10_split.json`。CIFAR-10 官方训练集按类别分为 45,000 张训练图和 5,000 张验证图，每类各 4,500 张和 500 张。训练期间只使用这两部分，10,000 张官方测试图由 `eval.py` 在最终评测时加载。复现实验时保留已有划分。

## 训练与评测

单次训练（`--method` 可选 `at` / `awp` / `rat_wp` / `uniform_awp` / `adaptive_awp`）：

```bash
CUDA_VISIBLE_DEVICES=0 python main.py --method rat_wp --seed 0 --epochs 200
```

在官方 10,000 张测试集上执行 Natural / PGD-20 / AutoAttack 评测：

```bash
CUDA_VISIBLE_DEVICES=0 python eval.py --exp-dir outputs/rat_wp_seed0 --batch-size 512
```

批量复现四种基线时，省略 `METHODS` 即可。

```bash
GPU=0 SEEDS="0 1 2" bash run.sh
```

### 自适应 AWP

独立的两轮冒烟测试与三种子主实验使用不同目录，避免复用调试检查点。

```bash
CUDA_VISIBLE_DEVICES=0 python main.py --method adaptive_awp --seed 0 --epochs 2 --exp-name smoke_adaptive
GPU=0 METHODS="adaptive_awp" SEEDS="0 1 2" EPOCHS=200 bash run.sh
```

[算法、消融参数、预算检查与三种子汇总](docs/adaptive-awp.md)

## 三种子主实验结果

[五种方法的评测表](results/eval_summary.csv)收录每种方法的 3 个种子，共 15 组。每组训练 200 轮，用验证 PGD-20 选模，然后在 10,000 张测试图上评测 Best 和 Last。自适应 AWP 的末轮标准 AutoAttack 准确率为 49.49 ± 0.15%（均值 ± 样本标准差）。[查看分种子结果与等预算对照](docs/adaptive-awp.md#三种子主实验结果)

```bash
python scripts/summarize_main.py results/eval_summary.csv
```

## 关键输出文件

- `outputs/<exp_name>/metrics.csv`：逐轮学习率、训练/验证耗时与精度日志
- `outputs/<exp_name>/layer_stats.csv`：逐轮 `layer1`～`layer4` 权重范数、梯度范数与扰动系数 $\gamma_l$
- `outputs/eval_summary.csv`：所有实验在官方测试集上的 `Best` / `Last` / `Diff` 汇总结果

# Layer-Wise Adaptive Adversarial Weight Perturbation (CIFAR-10)

基于 PreActResNet-18 与 CIFAR-10 数据集，复现 PGD-AT、Standard AWP、$\text{RAT}_{\text{WP}}$ 及等预算均匀 AWP 基线，并实现基于层间梯度敏感度的自适应对抗权重扰动方法。

## 环境配置

```bash
pip install -r requirements.txt
# 若环境中尚未安装 AutoAttack：
pip install git+[https://github.com/fra31/auto-attack.git](https://github.com/fra31/auto-attack.git)
```

## 数据集物理隔离划分

固定划分索引保存在 `splits/cifar10_split.json`（45,000 训练 / 5,000 验证，按类别分层抽样；官方 10,000 测试集仅在 `eval.py` 中加载）：

```bash
python scripts/make_split.py --data-dir ./data --output ./splits/cifar10_split.json --seed 42
```

## 训练与评测

单次训练（`--method` 可选 `at` / `awp` / `rat_wp` / `uniform_awp` / `adaptive_awp`）：

```bash
CUDA_VISIBLE_DEVICES=0 python main.py --method rat_wp --seed 0 --epochs 200
```

在官方 10,000 张测试集上执行 Natural / PGD-20 / AutoAttack 评测：

```bash
CUDA_VISIBLE_DEVICES=0 python eval.py --exp-dir outputs/rat_wp_seed0 --batch-size 512
```

一键批量复现：

```bash
GPU=0 SEEDS="0 1 2" bash run.sh
```

## 关键输出文件

- `outputs/<exp_name>/metrics.csv`：逐轮学习率、训练/验证耗时与精度日志
- `outputs/<exp_name>/layer_stats.csv`：逐轮 `layer1`～`layer4` 权重范数、梯度范数与扰动系数 $\gamma_l$
- `outputs/eval_summary.csv`：所有实验在官方测试集上的 `Best` / `Last` / `Diff` 汇总结果
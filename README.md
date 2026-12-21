# Layer-Wise Adaptive Adversarial Weight Perturbation (CIFAR-10)

基于 PreActResNet-18 与 CIFAR-10 数据集，复现 PGD-AT、Standard AWP、$\text{RAT}_{\text{WP}}$ 及等预算均匀 AWP 基线，并实现基于层间梯度敏感度的自适应对抗权重扰动方法。

## 从已归档结果复现图表

在包含 `results/` 的仓库根目录运行以下命令。出图只用 Python 标准库，已在 Python 3.11 上验证，可离线运行。无需安装训练依赖、下载 CIFAR-10 或加载模型权重。

```bash
python plot.py
```

打开 `figures/index.html` 查看全部 7 张图和 11 张表，页面支持下载 SVG、导出 3,360 像素宽的 PNG 和下载各张表的 CSV。图形按报告顺序编号，`figures/statistics.csv` 给出五种主实验方法的三种子统计。

- 图 1 至 3 展示验证曲线、四阶段系数、日志范数比和系数热力图。
- 图 4 至 6 展示 Best 与 Last 的配对差值、五种方法的收敛曲线以及自然准确率与 AutoAttack 的权衡。
- 图 7 与表 11 展示[四组消融](docs/adaptive-awp.md#消融与归档约定)相对种子 0 默认组的变化。`python plot.py --main-only` 可单独生成主实验图表。

`plot.py` 默认读取 [results/eval_summary.csv](results/eval_summary.csv) 和各目录的配置、逐轮指标、分层统计、评测 JSON。`results/smoke_layer_stats.csv` 仅用于报告的两轮核验表。目录或记录不完整时脚本会指出具体问题，不会用调试数据填充缺失值。

## 从头训练时的环境与数据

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

[评测总表](results/eval_summary.csv)包含 15 组主实验和 4 组单种子消融。主实验按五种方法分别统计，每种方法使用 3 个种子，消融结果单独比较。每组训练 200 轮，用验证 PGD-20 选模，然后在 10,000 张测试图上评测 Best 和 Last。自适应 AWP 的末轮标准 AutoAttack 准确率为 49.49 ± 0.15%（均值 ± 样本标准差）。[查看分种子结果与等预算对照](docs/adaptive-awp.md#三种子主实验结果)

```bash
python scripts/summarize_main.py results/eval_summary.csv
```

## 复现种子 0 的消融训练

默认对照使用已有的 `adaptive_awp_seed0`（β 为 0.9，从首轮介入）。下面的命令依次训练关闭 EMA、β 为 0.5、β 为 0.99 和前 100 轮均匀分配四个独立变体。每组 200 轮，使用原始 `eval.py` 在完整测试集评测 Best 与 Last。若已存在同名输出，脚本会退出以避免追加旧日志。

```bash
GPU=0 bash scripts/run_ablations.sh
```

## 文件位置

- `results/` 是版本化的复现实验记录。归档时仅复制 `config.json`、`metrics.csv`、`layer_stats.csv` 和 `eval_results.json`，并在总表中为每个新实验追加一行。
- `figures/` 由 `plot.py` 本地生成，Git 忽略该目录。
- `outputs/` 是本地训练目录，Git 忽略该目录以及模型权重和数据集。

- `outputs/<exp_name>/metrics.csv`：逐轮学习率、训练/验证耗时与精度日志
- `outputs/<exp_name>/layer_stats.csv`：逐轮 `layer1`～`layer4` 权重范数、梯度范数与扰动系数 $\gamma_l$
- `outputs/eval_summary.csv`：主实验在官方测试集上的 `Best` / `Last` / `Diff` 汇总结果
- `outputs/ablation_summary.csv` 保存消融实验的全量评测，归档后统一收录到 `results/eval_summary.csv`。

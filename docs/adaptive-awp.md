# Adaptive AWP 的分层预算与复现

训练入口和四种基线保持原样。`AdaptiveAWP` 只重写代理网络反向传播后的系数计算，直接使用 `main.py` 已提供的参数和日志字段。

## 单个训练批次

1. 在对抗样本上计算代理模型负交叉熵的梯度。此时代理参数仍与主模型相同，取范数不受梯度正负号影响。
2. 对每个残差阶段的所有多维权重，先分别合并梯度和权重的平方和，再取平方根。包含投影捷径，排除输入卷积、分类头、偏置和 BatchNorm 的一维参数。缺失的梯度按零计。
3. 用当前批的敏感度更新 EMA。首个介入批以当前值初始化，`--disable-ema` 直接使用当前值。介入前使用均匀系数且不累计 EMA。
4. 计算相对均值的比值，截断至 $[1/3,3]$，再对四维系数向量做一次归一化。截断限制最强与最弱阶段的系数比不超过 9。全部得分为零时退回均匀分配，非有限得分不写入 EMA。

$$
s_{l,t}=\frac{\lVert g_{l,t}\rVert_2}{\lVert W_{l,t}\rVert_2+10^{-12}},\quad
m_{l,t}=\beta m_{l,t-1}+(1-\beta)s_{l,t}
$$

$$
r_{l,t}=\operatorname{clip}\left(\frac{m_{l,t}}{\frac14\sum_j m_{j,t}},\frac13,3\right),\qquad
\gamma_{l,t}=\sqrt{2}\,\gamma\frac{r_{l,t}}{\sqrt{\sum_j r_{j,t}^2}}.
$$

每个批次都有 $\sum_l \gamma_{l,t}^2=2\gamma^2$。这约束的是四个阶段的**系数平方和**，实际权重扰动的范数还受各参数张量的权重范数影响。

| 方法 | layer1 至 layer4 的系数 | 系数平方和 |
| --- | --- | --- |
| `rat_wp` | $(0,0,\gamma,\gamma)$ | $2\gamma^2$ |
| `uniform_awp` | 各取 $\gamma/\sqrt{2}$ | $2\gamma^2$ |
| `adaptive_awp` | 按当批相对敏感度分配 | $2\gamma^2$ |

`awp` 还会作用于输入卷积和分类头，单独作为全网络参考。基类在代理更新后缩放权重差，主模型更新前后使用同一份已缩放的差值进行扰动与恢复。

## 参数与日志

- 默认使用 `--awp-gamma 0.01 --ema-beta 0.9 --adaptive-start-epoch 0 --awp-warmup 0`。关闭平滑用 `--disable-ema`，调整平滑强度用 `--ema-beta 0.5` 或 `--ema-beta 0.99`。
- `--adaptive-start-epoch 100` 保持前 100 轮均匀分配，从 CSV 第 101 轮开始自适应。`--awp-warmup 100` 则在前 100 轮完全不施加 AWP。消融实验应另设 `--exp-name`，不要覆盖默认主实验目录。
- `layer_stats.csv` 记录每轮的批均值，四个均值的平方和可能略小于单步预算。日志中的梯度与权重来自扰动后的主模型，不能据此精确还原代理模型的逐批得分。
- `metrics.csv` 的 `val_pgd20_acc` 选择 Best。只用 `eval.py` 默认的完整 10,000 张测试图评测 Best 与 Last，比较 Natural、PGD-20、标准 AutoAttack 和逐种子的 Best − Last（百分点）。不要将冒烟、截断评测或跳过 AutoAttack 的行放入主结果表。

## 两轮实测

使用完整的 45,000 / 5,000 划分、PreActResNet-18、种子 0、批大小 128、训练 PGD-10 和验证 PGD-20。两轮各有 352 个批次，逐批核对预算 $2\times10^{-4}$，最大绝对误差 $1.36\times10^{-19}$。下表是 `layer_stats.csv` 的系数均值，只验证调度和日志行为。

| 轮次 | layer1 | layer2 | layer3 | layer4 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.009267 | 0.006742 | 0.005793 | 0.005857 |
| 2 | 0.008978 | 0.007072 | 0.006061 | 0.005706 |

## 三种子主实验结果

每个种子训练 200 轮。按 5,000 张验证图上的 PGD-20 选 Best，Last 为第 200 轮。在完整的 10,000 张官方测试图上评测两个检查点。下表的 Natural、PGD-20 和标准 AutoAttack（AA）均按 **Best / Last** 排列，单位为 %。AA 差值为 Best 减 Last，以百分点计。

| 种子 | Best 轮次 | Natural | PGD-20 | AA | AA 差值 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 152 | 83.45 / 84.10 | 54.24 / 53.66 | 49.77 / 49.32 | +0.45 |
| 1 | 173 | 84.19 / 84.14 | 53.99 / 53.73 | 49.57 / 49.52 | +0.05 |
| 2 | 172 | 84.17 / 84.22 | 53.96 / 53.52 | 49.77 / 49.62 | +0.15 |

自适应 AWP 的末轮 AA 为 **49.49 ± 0.15%**。以相同种子的均匀 AWP 为参照，三次末轮 AA 变化依次为 −0.14、+0.15、+0.25 个百分点，配对均值和样本标准差为 +0.09 ± 0.20 个百分点。种子间的变化方向不一致，尚不能说明动态方案稳定占优。AA 的 Best − Last 配对差值比均匀分配平均大 0.05 个百分点，当前实验也没有显示出额外的过拟合缓解效果。所有差值均在逐种子计算后再舍入。

### 五种方法的对照

下表按种子 0、1、2 报告均值 ± 样本标准差。先按同一种子计算差值，再统计差值的样本标准差。

| 方法 | Last Natural（%） | Last PGD-20（%） | Last AA（%） | AA 差值（百分点） |
| --- | ---: | ---: | ---: | ---: |
| PGD-AT | 84.36 ± 0.17 | 42.85 ± 0.14 | 40.78 ± 0.20 | +6.77 ± 0.18 |
| 全网络 AWP | 82.24 ± 0.18 | 54.38 ± 0.10 | 49.53 ± 0.10 | +0.02 ± 0.11 |
| RAT-WP | 83.58 ± 0.10 | 52.50 ± 0.53 | 47.98 ± 0.18 | +0.43 ± 0.04 |
| 均匀 AWP | 84.23 ± 0.04 | 53.52 ± 0.13 | 49.40 ± 0.05 | +0.16 ± 0.26 |
| 自适应 AWP | 84.15 ± 0.06 | 53.64 ± 0.11 | 49.49 ± 0.15 | +0.22 ± 0.21 |

[19 组评测明细](../results/eval_summary.csv)包括上游提交 `24dba62` 的 12 行基线、3 组自适应主实验和 4 组消融。三个实验目录 [seed 0](../results/adaptive_awp_seed0/)、[seed 1](../results/adaptive_awp_seed1/)、[seed 2](../results/adaptive_awp_seed2/) 分别提供原始配置、逐轮指标、分层统计以及评测 JSON。数据集和模型权重未提交。

训练与评测基于本分支 `0511948` 的自适应算法和原版 `run.sh`、`eval.py`。为与基线协议对齐，评测沿用 AutoAttack 库的默认内部随机种子策略，不能保证重复评测逐位相同。

## 复核正式实验

`scripts/summarize_main.py` 从一个或多个 `eval_summary.csv` 读取 `<method>_seed0` 至 `<method>_seed2`。第一条命令只汇总自适应方法，第二条汇总已归档的全部五种方法。

```bash
python scripts/summarize_main.py results/eval_summary.csv --methods adaptive_awp
python scripts/summarize_main.py results/eval_summary.csv
```

输出为 CSV。三个种子每种指标各占一行，报告 Best、Last 及其配对差值的均值与样本标准差。脚本过滤另行命名的冒烟与消融，遇到缺失或重复的种子、未使用 10,000 张测试图、跳过 AutoAttack、精度越界或差值不一致时返回错误。

若汇总表旁有原始实验目录，脚本还会核对其 `config.json` 中的训练轮数、方法、种子和关键超参数。单独的 CSV 缺少这些训练设置和评测命令，归档时应同时保留配置与运行记录。

## 消融与归档约定

四个独立变体都用 `adaptive_awp` 和种子 0。下表的默认行同时作为两组消融的对照，只在主实验统计中计入一次。三个主实验名称精确匹配 `adaptive_awp_seed0`、`adaptive_awp_seed1`、`adaptive_awp_seed2`，不能只按 `method` 列对所有记录求平均。

| 实验目录 | 相对默认组的设置 | Best AA (%) | Last AA (%) | Last AA 相对默认组（百分点） |
| --- | --- | ---: | ---: | ---: |
| [`adaptive_awp_seed0`](../results/adaptive_awp_seed0/) | 默认 β = 0.9，首轮介入 | 49.77 | 49.32 | 基准 |
| [`adaptive_awp_seed0_no_ema`](../results/adaptive_awp_seed0_no_ema/) | `--disable-ema` | 49.59 | 49.64 | +0.32 |
| [`adaptive_awp_seed0_beta05`](../results/adaptive_awp_seed0_beta05/) | `--ema-beta 0.5` | 49.95 | 49.45 | +0.13 |
| [`adaptive_awp_seed0_beta099`](../results/adaptive_awp_seed0_beta099/) | `--ema-beta 0.99` | 49.73 | 49.38 | +0.06 |
| [`adaptive_awp_seed0_start100`](../results/adaptive_awp_seed0_start100/) | `--adaptive-start-epoch 100` | 49.95 | 49.53 | +0.21 |

每组训练 200 轮，Best 与 Last 均在 10,000 张测试图上评测。种子 0 下，关闭 EMA 的末轮 AutoAttack 准确率最高，为 49.64%，比默认组高 0.32 个百分点。这组单种子结果不足以判断关闭 EMA 能否稳定改善鲁棒性。

用 `python plot.py` 从 `results/` 生成报告图表。曲线按原始轮次对各个种子等权平均。两张热力图分别计算同一种子同一轮的梯度与权重范数之比、各轮实际记录的系数，再跨种子取均值。它们各用自己的颜色范围。汇总和差值均保留原始精度至最终显示，表格可能有 0.01 个百分点的舍入差异。

训练环境可运行 `python -m unittest discover -s tests -v`。只检查出图时可运行 `python -S -m unittest discover -s tests -p test_plot.py`，该命令禁用第三方包。

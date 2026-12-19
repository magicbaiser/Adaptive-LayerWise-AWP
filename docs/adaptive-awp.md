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

## 汇总正式实验

`scripts/summarize_main.py` 从一个或多个 `eval_summary.csv` 读取 `<method>_seed0` 至 `<method>_seed2`。下列第一条命令单独汇总自适应方法，第二条命令在四种基线完成后合并全组主实验。

```bash
python scripts/summarize_main.py outputs/eval_summary.csv --methods adaptive_awp
python scripts/summarize_main.py baselines/eval_summary.csv outputs/eval_summary.csv
```

输出为 CSV。三个种子每种指标各占一行，报告 Best、Last 及其配对差值的均值与样本标准差。脚本过滤另行命名的冒烟与消融，遇到缺失或重复的种子、未使用 10,000 张测试图、跳过 AutoAttack、精度越界或差值不一致时返回错误。

若汇总表旁有原始实验目录，脚本还会核对其 `config.json` 中的训练轮数、方法、种子和关键超参数。单独的 CSV 缺少这些训练设置和评测命令，归档时应同时保留配置与运行记录。

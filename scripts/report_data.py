"""Read the published runs. The plotting path deliberately needs no training libraries."""
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, stdev

from scripts.summarize_main import METHODS, METRICS, SEEDS, read_runs, summarize, validate_row

ADAPTIVE = "adaptive_awp"
CONTROL = "adaptive_awp_seed0"
METHOD_NAMES = dict(zip(METHODS, ("PGD-AT", "全网络 AWP", "RAT-WP", "均匀 AWP", "自适应 AWP")))
# Compare one setting at a time against the same real seed-0 run.
VARIANTS = {
    CONTROL + "_no_ema": ("关闭 EMA", {"disable_ema": True}),
    CONTROL + "_beta05": ("β = 0.5", {"ema_beta": 0.5}),
    CONTROL: ("β = 0.9", {}),
    CONTROL + "_beta099": ("β = 0.99", {"ema_beta": 0.99}),
    CONTROL + "_start100": ("第 101 轮介入", {"adaptive_start_epoch": 100}),
}
STAGES = range(1, 5)
PHASES = ((1, 99), (101, 149), (151, 200))


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def epoch_rows(path, length, required):
    try:
        rows = [{k: float(v) for k, v in row.items()} for row in read_csv(path)]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{path}: invalid number") from exc
    if len(rows) != length or any(row.get("epoch") != i for i, row in enumerate(rows, 1)):
        raise ValueError(f"{path}: expected epochs 1..{length} in order")
    if set(required).difference(rows[0]):
        raise ValueError(f"{path}: missing required columns")
    if not all(math.isfinite(v) for row in rows for v in row.values()):
        raise ValueError(f"{path}: non-finite value")
    return rows


def read_evaluation(directory, row):
    """Check the master CSV against the original per-experiment JSON."""
    path = directory / "eval_results.json"
    result = json.loads(path.read_text(encoding="utf-8"))
    validate_row(row)
    if set(row) != set(result) or result["exp_name"] != directory.name:
        raise ValueError(f"{path}: unexpected evaluation fields or experiment name")
    for field, value in result.items():
        actual = row[field] if isinstance(value, str) else float(row[field])
        if actual != value:
            raise ValueError(f"{path}: {field} differs from eval_summary.csv")
    return result


class Results:
    """Five three-seed methods, plus the four extra single-seed experiments."""

    def __init__(self, root: Path, main_only=False):
        csv_path = root / "eval_summary.csv"
        self.main = read_runs([csv_path])
        self.statistics = summarize(self.main)
        records = read_csv(csv_path)
        # An archive with no ablation runs can reproduce the main report. Once
        # any variant exists, a partial sweep must never look like a full one.
        extra = set(VARIANTS).difference({CONTROL})
        has_variants = any(row["exp_name"] in extra for row in records) or any(
            (root / name).exists() for name in extra
        )
        self.ablations = VARIANTS if has_variants and not main_only else {}
        expected = {row["exp_name"] for row in self.main.values()} | set(self.ablations)
        rows = {}
        for row in records:
            name = row["exp_name"]
            if name in expected:
                if name in rows:
                    raise ValueError(f"{csv_path}: duplicate evaluation for {name}")
                rows[name] = row
        missing = expected.difference(rows)
        if missing:
            raise ValueError(f"{csv_path}: missing evaluations for {', '.join(sorted(missing))}")

        control = json.loads((root / CONTROL / "config.json").read_text(encoding="utf-8"))
        self.metrics, self.layers, self.tests = {}, {}, {}
        layer_fields = [f"layer{i}_{f}" for i in STAGES for f in ("grad_norm", "weight_norm", "gamma")]
        for name, row in rows.items():
            d = root / name
            cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
            if cfg.get("exp_name") != name or cfg.get("epochs") != 200:
                raise ValueError(f"{d}: expected a named 200-epoch run")
            if name in self.ablations:
                _, overrides = self.ablations[name]
                expected_cfg = dict(control, exp_name=name, **overrides)
                if (cfg != expected_cfg or row["method"] != ADAPTIVE or int(row["seed"]) != 0):
                    raise ValueError(f"{d}: unexpected seed or ablation configuration")
            test = read_evaluation(d, row)
            metrics = epoch_rows(d / "metrics.csv", 200, ("val_nat_acc", "val_pgd20_acc", "lr"))
            layers = epoch_rows(d / "layer_stats.csv", 200, layer_fields)
            best = max(metrics, key=lambda r: r["val_pgd20_acc"])
            if best["epoch"] != test["best_epoch"]:
                raise ValueError(f"{d}: Best must be the first validation PGD-20 maximum")
            if any(not 0 <= r[k] <= 100 for r in metrics for k in ("val_nat_acc", "val_pgd20_acc")):
                raise ValueError(f"{d}: accuracy outside [0, 100]")
            for i in STAGES:
                if any(r[f"layer{i}_weight_norm"] <= 0 or r[f"layer{i}_grad_norm"] < 0
                       or r[f"layer{i}_gamma"] < 0 for r in layers):
                    raise ValueError(f"{d}: invalid layer{i} norm or coefficient")
            self.metrics[name], self.layers[name], self.tests[name] = metrics, layers, test

        self.smoke = epoch_rows(root / "smoke_layer_stats.csv", 2, layer_fields)
        self.gammas = [self.stage_mean(lambda r: 1000 * r[f"layer{i}_gamma"]) for i in STAGES]
        # The recorded norms are for the perturbed main model, not the proxy's per-batch EMA.
        self.ratios = [self.stage_mean(
            lambda r: r[f"layer{i}_grad_norm"] / r[f"layer{i}_weight_norm"]
        ) for i in STAGES]

    def series(self, method, field="val_pgd20_acc"):
        return [[r[field] for r in self.metrics[f"{method}_seed{s}"]] for s in SEEDS]

    def curve(self, method=ADAPTIVE, field="val_pgd20_acc"):
        return list(map(mean, zip(*self.series(method, field))))

    def stage_mean(self, getter):
        logs = [self.layers[f"{ADAPTIVE}_seed{s}"] for s in SEEDS]
        return [mean(map(getter, step)) for step in zip(*logs)]

    def scores(self, method, field):
        return [self.tests[f"{method}_seed{s}"][field] for s in SEEDS]


@dataclass
class Table:
    key: str
    title: str
    columns: list
    rows: list


def number(v, signed=False):
    return (("+" if signed and v > 0 else "") + f"{v:.2f}").replace("-", "−")


def estimate(values, signed=False):
    return f"{number(mean(values), signed)} ± {stdev(values):.2f}"


def report_tables(data):
    """Same values and ordering as the report. Round only after pairing and aggregation."""
    yield Table("methods", "五种方法的对照关系", ["方法", "扰动范围", "阶段系数", "对照目的"], [
        ["PGD-AT", "仅输入空间", "四个阶段均为 0", "测量基础鲁棒性"],
        ["全网络 AWP", "所有可扰动权重", "每个张量均为 γ", "全网络正则化"],
        ["RAT-WP", "第 3、4 阶段", "0，0，γ，γ", "固定深层分配"],
        ["均匀 AWP", "四个残差阶段", "各取 γ / √2", "固定均匀分配"],
        ["自适应 AWP", "四个残差阶段", "每批按敏感度分配", "检验动态调度"],
    ])
    yield Table("protocol", "主实验设置", ["项目", "主实验设置"], [
        ["网络与预处理", "PreActResNet-18，反射填充 4 像素后随机裁剪与水平翻转"],
        ["像素空间", "输入在 [0, 1] 内，标准化在模型前向内部执行"],
        ["训练与验证", "训练采用 PGD-10，验证采用 PGD-20，半径 8/255，步长 2/255"],
        ["随机种子与批量", "种子 0、1、2 各训练 200 轮。训练批量 128，验证批量 256"],
        ["模型优化器", "SGD，动量 0.9，权重衰减 0.0005。代理 SGD 学习率 0.01"],
        ["学习率", "初始 0.1，在训练进度达到 100 轮与 150 轮时分别降至 0.01、0.001"],
        ["权重扰动", "从首批介入，γ = 0.01，β = 0.9，每批的系数平方和为 0.0002"],
        ["自适应方法环境", "单张 A100 80 GB，Python 3.11，PyTorch 2.5.1，CUDA 11.8"],
    ])
    yield Table("smoke", "两轮冒烟测试的平均系数 × 1,000", ["轮次"] + [f"第 {i} 阶段" for i in STAGES], [
        [str(int(r["epoch"]))] + [f"{1000*r[f'layer{i}_gamma']:.3f}" for i in STAGES] for r in data.smoke
    ])

    rows = []
    for seed in SEEDS:
        logs = data.metrics[f"{ADAPTIVE}_seed{seed}"]
        best, last = max(logs, key=lambda r: r["val_pgd20_acc"]), logs[-1]
        a, b = best["val_pgd20_acc"], last["val_pgd20_acc"]
        rows.append([str(seed), str(int(best["epoch"])), number(a), number(b),
                     number(a - b, True), number(last["val_nat_acc"])])
    yield Table("validation", "验证集选模", ["种子", "Best 轮次", "Best PGD-20", "Last PGD-20", "差值", "Last 自然准确率"], rows)

    pgd = data.curve()
    rows = []
    for t in (100, 150):
        before, after = mean(pgd[t - 11:t - 1]), mean(pgd[t:t + 10])
        rows.append([f"第 {t} 轮", f"{t-10} 至 {t-1} 轮", number(before), f"{t+1} 至 {t+10} 轮",
                     number(after), number(after-before, True)])
    yield Table("lr", "学习率衰减前后的验证 PGD-20", ["衰减节点", "前 10 轮", "均值（%）", "后 10 轮", "均值（%）", "变化（百分点）"], rows)

    rows = []
    for a, b in PHASES:
        vals = [mean(series[a-1:b]) for series in data.gammas]
        rows.append([f"{a} 至 {b} 轮"] + [f"{v:.3f}" for v in vals] + [f"第 {vals.index(max(vals))+1} 阶段"])
    yield Table("stages", "分阶段系数均值 × 1,000", ["训练区间", "阶段 1", "阶段 2", "阶段 3", "阶段 4", "均值最高"], rows)

    rows = []
    for seed in SEEDS:
        r = data.tests[f"{ADAPTIVE}_seed{seed}"]
        pairs = [number(r[f"best_{m}_acc"]) + " / " + number(r[f"last_{m}_acc"]) for m in METRICS]
        rows.append([str(seed), str(r["best_epoch"]), *pairs, number(r["diff_aa_acc"], True)])
    yield Table("test", "各个种子的测试准确率（Best / Last）", ["种子", "Best 轮次", "自然准确率", "PGD-20", "AutoAttack", "AA 差值"], rows)

    rows = []
    for m, label in zip(METRICS, ("自然准确率", "PGD-20", "AutoAttack")):
        rows.append([label] + [estimate(data.scores(ADAPTIVE, f"{phase}_{m}_acc"), phase == "diff")
                               for phase in ("best", "last", "diff")])
    yield Table("stats", "自适应 AWP 的三种子统计", ["指标", "Best", "Last", "配对差值"], rows)

    rows = []
    for field, label in zip(("last_nat_acc", "last_pgd20_acc", "last_aa_acc", "diff_aa_acc"),
                            ("末轮自然准确率", "末轮 PGD-20", "末轮 AutoAttack", "AA 过拟合差值")):
        diffs = [x - y for x, y in zip(data.scores(ADAPTIVE, field), data.scores("uniform_awp", field))]
        rows.append([label] + [number(x, True) for x in diffs] + [estimate(diffs, True)])
    yield Table("paired", "同一种子下的等预算比较", ["自适应减均匀（百分点）", "种子 0", "种子 1", "种子 2", "均值 ± 样本标准差"], rows)

    rows = [[METHOD_NAMES[m]] + [estimate(data.scores(m, f"last_{k}_acc")) for k in METRICS]
            + [estimate(data.scores(m, "diff_aa_acc"), True)] for m in METHODS]
    yield Table("comparison", "五种方法的末轮测试结果", ["方法", "自然（%）", "PGD-20（%）", "AA（%）", "AA 差值（百分点）"], rows)

    if data.ablations:
        rows = []
        for name, (label, _) in data.ablations.items():
            r = data.tests[name]
            rows.append([label] + [number(r[f"last_{m}_acc"]) for m in METRICS] + [number(r["diff_aa_acc"], True)])
        yield Table("ablations", "平滑与介入时机消融（种子 0）", ["种子 0", "Last 自然", "Last PGD-20", "Last AA", "AA 差值"], rows)

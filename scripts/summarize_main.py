"""Summarize paired Best/Last evaluation results for the three main seeds."""
import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path

METHODS = ("at", "awp", "rat_wp", "uniform_awp", "adaptive_awp")
SEEDS = (0, 1, 2)
METRICS = ("nat", "pgd20", "aa")


def validate_row(row):
    """Check the fields that eval.py writes. Differences may be negative."""
    if int(row["n_examples"]) != 10000 or not 1 <= int(row["best_epoch"]) <= 200:
        raise ValueError("expected 10,000 test examples and a Best epoch in [1, 200]")
    for metric in METRICS:
        best, last, diff = (float(row[f"{p}_{metric}_acc"]) for p in ("best", "last", "diff"))
        if not (0 <= best <= 100 and 0 <= last <= 100):
            raise ValueError(f"invalid or skipped {metric} accuracy")
        if not math.isclose(best - last, diff, abs_tol=0.00051):
            raise ValueError(f"inconsistent {metric} Best - Last")


def read_runs(paths, methods=METHODS):
    """Keep the canonical run.sh names, excluding smoke and named ablation runs."""
    expected = {f"{m}_seed{s}": (m, s) for m in methods for s in SEEDS}
    runs = {}
    for path in paths:
        with path.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if "exp_name" not in (reader.fieldnames or ()):
                raise ValueError(f"{path}: missing exp_name")
            for row in reader:
                name = row["exp_name"]
                if name not in expected:
                    continue
                key = expected[name]
                try:
                    if key in runs:
                        raise ValueError("duplicate main run")
                    if (row["method"], int(row["seed"])) != key:
                        raise ValueError("method or seed differs from exp_name")
                    validate_row(row)
                    # When original experiment folders are present, also catch
                    # short runs or ablations saved with a canonical name.
                    config = path.parent / name / "config.json"
                    if config.is_file():
                        cfg = json.loads(config.read_text(encoding="utf-8"))
                        required = dict(method=key[0], seed=key[1], epochs=200,
                                        batch_size=128, lr_max=0.1, momentum=0.9, weight_decay=5e-4,
                                        attack_iters=10, attack_iters_val=20, epsilon=8, pgd_alpha=2)
                        if key[0] == "adaptive_awp":
                            required.update(ema_beta=0.9, disable_ema=False, adaptive_start_epoch=0)
                        if key[0] != "at":
                            required.update(awp_gamma=0.01, awp_warmup=0)
                        for field, value in required.items():
                            if cfg.get(field) != value:
                                raise ValueError(f"non-default {field} in {config}")
                except (KeyError, ValueError, TypeError) as exc:
                    raise ValueError(f"{path}:{reader.line_num} ({name}): {exc}") from exc
                runs[key] = row
    return runs


def summarize(runs, methods=METHODS):
    missing = [f"{m}_seed{s}" for m in methods for s in SEEDS if (m, s) not in runs]
    if missing:
        raise ValueError("missing full evaluations: " + ", ".join(missing))
    rows = []
    for method in methods:
        for metric in METRICS:
            row = {"method": method, "metric": metric, "n_seeds": len(SEEDS)}
            for phase in ("best", "last", "diff"):
                # Aggregate differences *within the same seed* before computing sample SD.
                values = [float(runs[method, s][f"{phase}_{metric}_acc"]) for s in SEEDS]
                row[f"{phase}_mean"] = f"{statistics.mean(values):.3f}"
                row[f"{phase}_std"] = f"{statistics.stdev(values):.3f}"
            rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="*", type=Path, default=[Path(__file__).resolve().parents[1] / "results/eval_summary.csv"])
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    args = parser.parse_args()
    methods = tuple(dict.fromkeys(args.methods))
    try:
        rows = summarize(read_runs(args.inputs, methods), methods)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()

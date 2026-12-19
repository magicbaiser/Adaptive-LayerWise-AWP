"""Synthetic rows only. No benchmark results are created by these tests."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

from scripts.summarize_main import METRICS, read_runs, summarize

ADAPTIVE = ("adaptive_awp",)


def sample(seed):
    row = dict(method="adaptive_awp", seed=seed, exp_name=f"adaptive_awp_seed{seed}",
               best_epoch=123, n_examples=10000)
    for metric in METRICS:
        row[f"best_{metric}_acc"] = 50 + seed
        row[f"last_{metric}_acc"] = 51
        row[f"diff_{metric}_acc"] = seed - 1
    return row


class SummaryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write(self, name, rows):
        path = self.root / name
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=sample(0).keys())
            writer.writeheader()
            writer.writerows(rows)
        return path

    def test_multiple_csvs_exclude_ablation_and_preserve_paired_differences(self):
        files = [self.write("a.csv", [sample(0), dict(sample(0), exp_name="ablation")]),
                 self.write("b.csv", [sample(1), sample(2)])]
        result = summarize(read_runs(files), ADAPTIVE)
        self.assertEqual([r["metric"] for r in result], list(METRICS))
        for row in result:
            self.assertEqual((row["diff_mean"], row["diff_std"]), ("0.000", "1.000"))
            self.assertEqual((row["last_mean"], row["last_std"]), ("51.000", "0.000"))

    def test_missing_or_repeated_seeds_are_rejected(self):
        path = self.write("eval.csv", [sample(0), sample(1)])
        with self.assertRaisesRegex(ValueError, "missing"):
            summarize(read_runs([path]), ADAPTIVE)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            read_runs([path, path])

    def test_reject_short_training_if_config_is_available(self):
        path = self.write("eval.csv", [sample(0)])
        folder = self.root / "adaptive_awp_seed0"
        folder.mkdir()
        (folder / "config.json").write_text(json.dumps(dict(method="adaptive_awp", seed=0, epochs=2)))
        with self.assertRaisesRegex(ValueError, "epochs"):
            read_runs([path])

    def test_reject_truncated_skipped_or_inconsistent_evaluations(self):
        for change in (dict(n_examples=100), dict(last_aa_acc=-1), dict(last_nat_acc="nan"),
                       dict(diff_pgd20_acc=10), dict(method="awp"), dict(seed=1)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                read_runs([self.write("eval.csv", [dict(sample(0), **change)])])

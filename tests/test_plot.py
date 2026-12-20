"""Offline replay and validation checks using only the public results archive."""
import csv
import json
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile
import unittest
from xml.etree import ElementTree

from plot import generate
from scripts.report_data import CONTROL, Results, VARIANTS, read_csv, report_tables

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


class PlotTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.work = Path(work.name)

    def test_cli_works_without_site_packages_or_training_outputs(self):
        # Run from a different directory with an empty output directory.
        dest = self.work / "figures"
        subprocess.run([sys.executable, "-S", str(ROOT / "plot.py"), "--out-dir", str(dest)],
                       cwd=self.work, check=True, capture_output=True)
        figures = sorted(dest.glob("*.svg"))
        tables = sorted((dest / "tables").glob("*.csv"))
        has_sweep = any((RESULTS / n).exists() for n in VARIANTS if n != CONTROL)
        self.assertEqual((len(figures), len(tables)), (7, 11) if has_sweep else (6, 10))
        page = (dest / "index.html").read_text(encoding="utf-8")
        for f in figures:
            chart = f.read_text(encoding="utf-8")
            self.assertEqual(ElementTree.fromstring(chart).tag, "{http://www.w3.org/2000/svg}svg")
            self.assertIn(chart, page)
        for f in tables:
            self.assertIn(f"tables/{f.name}", page)
        self.assertNotIn("https://", page)
        self.assertEqual(len(read_csv(dest / "statistics.csv")), 15)
        again = self.work / "second"
        generate(RESULTS, again)
        for f in dest.rglob("*"):
            if f.is_file():
                self.assertEqual(f.read_bytes(), (again / f.relative_to(dest)).read_bytes(), f.name)

    def test_aggregates_are_seed_paired_and_exclude_variants(self):
        data = Results(RESULTS)
        tables = {t.key: t for t in report_tables(data)}
        self.assertEqual(len(data.main), 15)
        scores = [json.loads((RESULTS / f"adaptive_awp_seed{s}" / "eval_results.json").read_text())
                  for s in range(3)]
        last = [r["last_aa_acc"] for r in scores]
        diff = [r["best_aa_acc"] - r["last_aa_acc"] for r in scores]
        self.assertEqual(tables["stats"].rows[2][2],
                         f"{statistics.mean(last):.2f} ± {statistics.stdev(last):.2f}")
        self.assertEqual(tables["stats"].rows[2][3].split(" ± ")[1], f"{statistics.stdev(diff):.2f}")
        if data.ablations:
            self.assertEqual(len(data.tests), 19)
            self.assertEqual(len(tables["ablations"].rows), 5)
            self.assertEqual(tables["ablations"].rows[2][3], f"{last[0]:.2f}")
            self.assertEqual(Results(RESULTS, main_only=True).statistics, data.statistics)

    def test_heatmap_averages_within_seed_ratios(self):
        data = Results(RESULTS, main_only=True)
        for stage in range(1, 5):
            rows = [read_csv(RESULTS / f"adaptive_awp_seed{s}" / "layer_stats.csv") for s in range(3)]
            for epoch in (0, 99, 150, 199):
                raw = [float(r[epoch][f"layer{stage}_grad_norm"]) /
                       float(r[epoch][f"layer{stage}_weight_norm"]) for r in rows]
                self.assertAlmostEqual(data.ratios[stage-1][epoch], sum(raw) / 3)
                gamma = [float(r[epoch][f"layer{stage}_gamma"]) for r in rows]
                self.assertAlmostEqual(data.gammas[stage-1][epoch], 1000 * sum(gamma) / 3)

    def test_bad_epoch_sequence_and_mismatched_evaluation_fail_before_writing(self):
        src = Path(shutil.copytree(RESULTS, self.work / "results"))
        dest = self.work / "new"
        log = src / CONTROL / "metrics.csv"
        content = log.read_bytes()
        log.write_bytes(b"".join(content.splitlines(True)[:-1]))
        with self.assertRaisesRegex(ValueError, "epochs"):
            generate(src, dest)
        self.assertFalse(dest.exists())
        log.write_bytes(content)
        f = src / CONTROL / "eval_results.json"
        row = json.loads(f.read_text())
        row["last_nat_acc"] -= 1
        f.write_text(json.dumps(row))
        with self.assertRaisesRegex(ValueError, "last_nat_acc"):
            generate(src, dest)

    def test_incomplete_sweep_cannot_silently_bias_the_summary(self):
        src = Path(shutil.copytree(RESULTS, self.work / "results"))
        missing = CONTROL + "_beta05"
        (src / missing).mkdir(exist_ok=True)
        f = src / "eval_summary.csv"
        rows = read_csv(f)
        with f.open("w", newline="", encoding="utf-8") as out:
            writer = csv.DictWriter(out, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(r for r in rows if r["exp_name"] != missing)
        with self.assertRaisesRegex(ValueError, "missing evaluations"):
            Results(src)
        self.assertEqual(len(Results(src, main_only=True).tests), 15)


if __name__ == "__main__":
    unittest.main()

"""Reproduce the report offline from the versioned results, using only Python's stdlib."""
import argparse
import csv
from html import escape
from pathlib import Path
from string import Template

from scripts.report_data import Results, report_tables
from scripts.report_figures import figures

ROOT = Path(__file__).resolve().parent
CAPTIONS = (
    "横轴为训练轮次。曲线取三个种子的逐轮均值，浅色带为 PGD-20 的种子间范围。",
    "每轮先对批次取均值，再对三个种子取均值。虚线对应均匀分配，系数乘以 1,000。",
    "上图为主模型每轮记录的梯度与权重范数之比，下图为实际分配的系数。两幅热图独立定标。"
    "日志无法精确还原代理模型逐批的 EMA。",
    "每个点都来自同一种子的两个检查点。零线右侧表示 Best 更高，左侧表示 Last 更高。",
    "左图比较五种方法，竖线为学习率衰减节点。右图放大四种 AWP 在最后 50 轮的差异。",
    "横轴为末轮自然准确率，纵轴为标准 AutoAttack 准确率。右图比较均匀与自适应 AWP，误差线为样本标准差。",
    "种子 0，参照组为 β = 0.9 且从首轮介入。左栏为末轮准确率变化，右栏为过拟合差值变化。"
    "单位为百分点。绿色表示末轮准确率提高或过拟合差值缩小。",
)


def write_csv(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(rows)


def table_section(i, table, path):
    def cells(items, tag):
        return "".join(f"<{tag}>{escape(s)}</{tag}>" for s in items)

    head = cells(table.columns, "th")
    rows = "".join(f"<tr>{cells(row, 'td')}</tr>" for row in table.rows)
    return (
        f'<section id="table-{i}"><div class="heading"><h3>表 {i}　{escape(table.title)}</h3>'
        f'<a href="{path}" download>下载 CSV</a></div><div class="scroll">'
        f'<table><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table></div></section>'
    )


def generate(results_dir, destination, main_only=False):
    data = Results(results_dir, main_only)
    charts = list(figures(data))
    tables = list(report_tables(data))
    template = Template((ROOT / "scripts" / "gallery.html").read_text(encoding="utf-8"))

    (destination / "tables").mkdir(parents=True, exist_ok=True)
    blocks, navigation = [], []
    for i, chart in enumerate(charts, 1):
        file = f"figure-{i}.svg"
        svg = chart.render()
        (destination / file).write_text(svg, encoding="utf-8")
        title = escape(chart.title)
        navigation.append(f'<a href="#figure-{i}">{i:02d}　{title}</a>')
        blocks.append(
            f'<figure id="figure-{i}"><div class="heading"><h2>图 {i}　{title}</h2>'
            f'<div class="actions"><button class="zoom" type="button" aria-pressed="false">放大</button>'
            f'<a href="{file}" download>SVG</a>'
            f'<button type="button" data-name="figure-{i}">导出 PNG</button></div></div>'
            f'<div class="scroll">{svg}</div><figcaption>{CAPTIONS[i-1]}</figcaption></figure>'
        )
    tabular = []
    for i, table in enumerate(tables, 1):
        file = f"tables/{i:02d}-{table.key}.csv"
        write_csv(destination / file, table.columns, table.rows)
        tabular.append(table_section(i, table, file))

    write_csv(destination / "statistics.csv", data.statistics[0].keys(),
              (row.values() for row in data.statistics))
    page = template.substitute(
        total=len(data.tests), count=len(charts), table_count=len(tables),
        navigation="\n".join(navigation), figures="\n".join(blocks), tables="\n".join(tabular),
    )
    (destination / "index.html").write_text(page, encoding="utf-8")
    return len(charts), len(tables)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "figures")
    parser.add_argument("--main-only", action="store_true", help="omit the seed-0 ablation panel and table")
    args = parser.parse_args()
    try:
        num_figs, num_tables = generate(args.results_dir, args.out_dir, args.main_only)
    except (OSError, ValueError, KeyError, TypeError, csv.Error) as exc:
        parser.error(str(exc))
    print(f"Created {num_figs} figures and {num_tables} tables. Open {args.out_dir / 'index.html'}")


if __name__ == "__main__":
    main()

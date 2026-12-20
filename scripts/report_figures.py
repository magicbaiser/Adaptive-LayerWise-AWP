"""Deterministic, headless SVG figures. All coordinates use a shared 1120-unit canvas."""
import math
from html import escape
from statistics import mean, stdev

from scripts.report_data import ADAPTIVE, CONTROL, STAGES, number
from scripts.summarize_main import METHODS, METRICS, SEEDS

WIDTH = 1120
INK, MUTED, GRID = "#142d3c", "#465e6b", "#d8e2e6"
TEAL, ORANGE, BLUE, PURPLE = "#007367", "#b85519", "#325fac", "#76528b"
STAGE_COLORS = (BLUE, ORANGE, TEAL, PURPLE)
METHODS_STYLE = {
    "at": ("PGD-AT", "#697786"),
    "awp": ("Full AWP", BLUE),
    "rat_wp": ("RAT-WP", PURPLE),
    "uniform_awp": ("Uniform", ORANGE),
    "adaptive_awp": ("Adaptive", TEAL),
}


def positions(lo, hi, start, end):
    return lambda value: start + (end - start) * (value - lo) / (hi - lo)


class SVG:
    def __init__(self, title, height):
        self.title, self.height = title, height
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" '
            f'width="{WIDTH}" height="{height}" role="img" font-family="DejaVu Sans, Arial, sans-serif">',
            f'<title>{escape(title)}</title>',
            '<rect width="100%" height="100%" fill="white"/>',
        ]

    def text(self, x, y, value, anchor="start", size=18, color=MUTED, bold=False):
        self.parts.append(
            f'<text x="{x:.2f}" y="{y:.2f}" fill="{color}" font-size="{size}" '
            f'text-anchor="{anchor}" font-weight="{700 if bold else 400}">{escape(str(value))}</text>'
        )

    def line(self, x1, y1, x2, y2, color=GRID, width=1.1, dashed=False):
        dash = ' stroke-dasharray="7 6"' if dashed else ""
        self.parts.append(
            f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
            f'stroke="{color}" stroke-width="{width}"{dash}/>'
        )

    def dot(self, x, y, color, label, radius=5):
        self.parts.append(
            f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{radius}" fill="{color}" stroke="white" '
            f'stroke-width="1.2"><title>{escape(label)}</title></circle>'
        )

    def legend(self, items, start, spacing):
        for i, (label, color) in enumerate(items):
            x = start + i * spacing
            self.line(x, 19, x+26, 19, color, 3.5, label == "Uniform ref.")
            self.text(x+33, 25, label, size=17, color=INK)

    def render(self):
        return "\n".join(self.parts + ["</svg>", ""])


def traces(svg, lines, ticks, *, band=None, uniform=False, left=56, right=1094,
           start=1, end=200, xticks=(1, 50, 100, 150, 200), top=49):
    """Show raw epoch means, marking the LR transitions only on full training curves."""
    bottom = svg.height - 35
    x = positions(start, end, left, right)
    y = positions(ticks[0], ticks[-1], bottom, top)
    for level in ticks:
        svg.text(left-12, y(level)+6, f"{level:g}", "end", 16)
        svg.line(left, y(level), right, y(level))
    for epoch in xticks:
        svg.text(x(epoch), bottom+25, epoch, "middle", 16)
    for epoch in (100, 150):
        if start < epoch < end:
            svg.line(x(epoch), top, x(epoch), bottom, "#839aa5", 1.6, True)
    if uniform:
        ref = y(10 / math.sqrt(2))
        svg.line(left, ref, right, ref, MUTED, 1.7, True)

    def points(curve, reverse=False):
        if min(curve[start-1:end]) < ticks[0] or max(curve[start-1:end]) > ticks[-1]:
            raise ValueError(f"{svg.title}: series outside axis limits")
        order = range(end, start-1, -1) if reverse else range(start, end+1)
        return " ".join(f"{x(i):.2f},{y(curve[i-1]):.2f}" for i in order)

    if band:
        bounds = points(list(map(min, zip(*band)))) + " " + points(list(map(max, zip(*band))), True)
        svg.parts.append(f'<polygon points="{bounds}" fill="#cce9e4"/>')
    for label, color, curve in lines:
        svg.parts.append(
            f'<polyline points="{points(curve)}" fill="none" stroke="{color}" stroke-width="2.5" '
            f'stroke-linejoin="round" stroke-linecap="round"><title>{escape(label)}</title></polyline>'
        )
        svg.dot(x(end), y(curve[end-1]), color, f"{label}, epoch {end}: {curve[end-1]:.3f}")


def validation(data):
    fig = SVG("自适应 AWP 的自然与鲁棒验证准确率", 425)
    lines = [("Natural", BLUE, data.curve(field="val_nat_acc")), ("PGD-20", TEAL, data.curve())]
    fig.text(8, 25, "Validation accuracy (%)", bold=True)
    fig.text(544, 25, "Epochs 1–200", "middle", 16)
    fig.legend([(a, b) for a, b, _ in lines], 800, 168)
    traces(fig, lines, [0, 20, 40, 60, 80, 100], band=data.series(ADAPTIVE))
    return fig


def coefficients(data):
    fig = SVG("四阶段扰动系数与等预算均匀分配", 345)
    lines = [(f"Layer {i}", STAGE_COLORS[i-1], data.gammas[i-1]) for i in STAGES]
    fig.text(8, 25, "Stage γ × 1,000", bold=True)
    fig.legend([(a, b) for a, b, _ in lines] + [("Uniform ref.", MUTED)], 402, 141)
    lo = math.floor(min(7, *(min(line) for line in data.gammas)))
    hi = math.ceil(max(8, *(max(line) for line in data.gammas)))
    traces(fig, lines, range(lo, hi+1), uniform=True)
    return fig


def heatmaps(data):
    fig = SVG("主模型范数比与扰动系数的逐轮热力图", 305)
    left, right = 90, 1098
    step = (right-left)/200
    for index, (label, rows, dark) in enumerate((
        ("Logged gradient / weight norm", data.ratios, (0, 93, 85)),
        ("Stage γ × 1,000", data.gammas, (44, 70, 149)),
    )):
        top = 38 + index*140
        lo, hi = min(map(min, rows)), max(map(max, rows))

        def tile(x, y, w, h, t, hint=""):
            rgb = [round(a+(b-a)*t) for a, b in zip((234, 244, 246), dark)]
            color = "#{:02x}{:02x}{:02x}".format(*rgb)
            tip = f"<title>{escape(hint)}</title>" if hint else ""
            fig.parts.append(
                f'<rect shape-rendering="crispEdges" x="{x:.3f}" y="{y}" width="{w:.3f}" height="{h}" fill="{color}">{tip}</rect>'
            )

        fig.text(8, top-14, label, bold=True)
        fig.text(879, top-14, f"{lo:.3f}", "end", 16)
        fig.text(1098, top-14, f"{hi:.3f}", "end", 16)
        for i in range(70):
            tile(890+i*2, top-27, 2.05, 14, i/69)
        for j, series in enumerate(rows):
            fig.text(left-10, top+17+23*j, f"Layer {j+1}", "end", 16)
            for i, v in enumerate(series):
                tile(left+i*step, top+23*j, step+.06, 22, (v-lo)/(hi-lo or 1),
                     f"Layer {j+1}, epoch {i+1}: {v:.6f}")
        for t in (100, 150):
            fig.line(left+t*step, top, left+t*step, top+91, "#ffffff", 1.6, True)
    for epoch in (1, 50, 100, 150, 200):
        fig.text(left+(epoch-.5)*step, 294, epoch, "middle", 16)
    return fig


def paired(data):
    fig = SVG("三个种子的 Best 减 Last 配对差值", 236)
    rows = [data.scores(ADAPTIVE, f"diff_{metric}_acc") for metric in METRICS]
    extent = max(.2, math.ceil(max(abs(v) for row in rows for v in row)*5)/5)
    x = positions(-extent, extent, 175, 993)
    fig.text(8, 25, "Best − Last (percentage points)", bold=True)
    for s in SEEDS:
        fig.dot(582+146*s, 19, STAGE_COLORS[s], f"Seed {s}", 6)
        fig.text(599+146*s, 25, f"Seed {s}", size=17, color=INK)
    fig.text(1109, 25, "Mean", "end", 17, bold=True)
    for t in range(-2, 3):
        v = t*extent/2
        fig.line(x(v), 42, x(v), 202, MUTED if t == 0 else GRID, 1.4)
        fig.text(x(v), 226, f"{v:g}", "middle", 16)
    for j, (label, row) in enumerate(zip(("Natural", "PGD-20", "AutoAttack"), rows)):
        y = 69 + 52*j
        fig.text(8, y+6, label, color=INK, bold=j == 2)
        fig.line(x(min(row)), y, x(max(row)), y, "#a4bac1", 3)
        for s, v in enumerate(row):
            fig.dot(x(v), y+(s-1)*6, STAGE_COLORS[s], f"Seed {s}: {v:+.2f}", 5.8)
        fig.text(1109, y+6, number(mean(row), True), "end", color=INK, bold=True)
    return fig


def comparison(data):
    fig = SVG("五种方法的验证集 PGD-20 收敛曲线", 333)
    lines = [(*METHODS_STYLE[m], data.curve(m)) for m in METHODS]
    fig.text(8, 25, "Validation PGD-20 (%)", bold=True)
    fig.legend(list(METHODS_STYLE.values()), 346, 152)
    fig.text(391, 60, "All methods · epochs 1–200", "middle", 16)
    fig.text(952, 60, "AWP variants · epochs 151–200", "middle", 16)
    traces(fig, lines, [15, 25, 35, 45, 55, 60], right=739, top=78)
    late = [v for _, _, curve in lines[1:] for v in curve[150:]]
    lo, hi = math.floor(min(late)), math.ceil(max(late))
    traces(fig, lines[1:], range(lo, max(lo+1, hi)+1), start=151, left=813,
           xticks=(151, 175, 200), top=78)
    return fig


def tradeoff(data):
    fig = SVG("末轮自然准确率与 AutoAttack 准确率的权衡", 284)
    rows = {m: [data.scores(m, name) for name in ("last_nat_acc", "last_aa_acc")] for m in METHODS}
    for j in (0, 1):
        left, right = 58 + 568*j, 529 + 568*j
        xs, ys = ((82, 83, 84, 84.6), (40, 45, 50)) if j == 0 else (
            (84, 84.1, 84.2, 84.3, 84.4), (49.2, 49.4, 49.6, 49.8))
        x, y = positions(xs[0], xs[-1], left, right), positions(ys[0], ys[-1], 219, 45)
        fig.text(left, 23, ("All methods" if j == 0 else "Zoom · mean ± sample SD"), bold=True)
        fig.text(right, 23, "AutoAttack (%)", "end", 16)
        fig.text((left+right)/2, 276, "Natural accuracy (%)", "middle", 16)
        for t in xs:
            fig.line(x(t), 45, x(t), 219)
            fig.text(x(t), 248, f"{t:g}", "middle", 16)
        for t in ys:
            fig.line(left, y(t), right, y(t))
            fig.text(left-9, y(t)+5, f"{t:g}", "end", 16)
        for m in (METHODS if j == 0 else ("uniform_awp", ADAPTIVE)):
            label, color = METHODS_STYLE[m]
            xv, yv = rows[m]
            a, b = mean(xv), mean(yv)
            px, py = x(a), y(b)
            if j:
                fig.line(x(a-stdev(xv)), py, x(a+stdev(xv)), py, color, 2.5)
                fig.line(px, y(b-stdev(yv)), px, y(b+stdev(yv)), color, 2.5)
                if m == ADAPTIVE:
                    fig.text(left+8, py-25, label, color=color, bold=True)
                else:
                    fig.text(right-6, py+39, label, "end", color=color, bold=True)
            elif m in ("at", "awp", "rat_wp"):
                dx, dy = {"at": (-12, -10), "awp": (12, 22), "rat_wp": (-13, 23)}[m]
                fig.text(px+dx, py+dy, label, "start" if dx > 0 else "end", 16, color, True)
            fig.dot(px, py, color, f"{label}: {a:.3f}%, {b:.3f}%", 6.5)
    return fig


def ablation(data):
    fig = SVG("平滑强度与介入时机相对默认组的变化", 234)
    labels = ("No EMA", "β = 0.5", "β = 0.9 (ref.)", "β = 0.99", "Start at 101")
    for j, (field, title) in enumerate((("last_aa_acc", "Last AA"), ("diff_aa_acc", "Best − Last AA"))):
        diffs = [data.tests[n][field] - data.tests[CONTROL][field] for n in data.ablations]
        extent = max(.1, max(map(abs, diffs)))
        left = 192+478*j
        x = positions(-extent, extent, left, left+318)
        fig.text(left, 22, title+" vs. reference (pp)", bold=True)
        fig.line(x(0), 33, x(0), 227, "#9bb0b7", 1.4)
        for i, (label, v) in enumerate(zip(labels, diffs)):
            y = 53+39*i
            if not j:
                fig.text(8, y+5, label, color=INK, bold=i == 2)
            improves = v > 0 if j == 0 else v < 0
            color = MUTED if not v else (TEAL if improves else ORANGE)
            fig.line(left, y, left+318, y, GRID)
            fig.line(x(0), y, x(v), y, color, 5)
            fig.dot(x(v), y, color, number(v, True), 5.5)
            fig.text(left+433, y+5, number(v, True), "end", 17, INK, True)
    return fig


def figures(data):
    for fn in (validation, coefficients, heatmaps, paired, comparison, tradeoff):
        yield fn(data)
    if data.ablations:
        yield ablation(data)

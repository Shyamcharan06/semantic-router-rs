"""Regenerates the website's learning-curve chart from learning_curve.py's output.

Reads eval/data/learning_curve.json and rewrites the block between the
`learning-curve:start` / `learning-curve:end` markers in docs/index.html
with an inline SVG plus a table view. The SVG uses the page's own CSS
variables (--s1..--s4 for series, --board-* / --muted for chrome), so it
follows the site's light/dark theme, which a PNG can't.

Usage (after eval/learning_curve.py):
    python eval/site_chart.py
"""

import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).parent.parent
DATA = ROOT / "eval" / "data" / "learning_curve.json"
PAGE = ROOT / "docs" / "index.html"

SERIES = [("cosine similarity", "s1"), ("logistic regression", "s2"), ("MLP", "s3"), ("XGBoost", "s4")]
TESTS = [("public test (n=500)", "public test &middot; n=500"), ("hand-written (n=100)", "hand-written &middot; n=100")]
SIZES = [6, 12, 25, 50, 100, 200, 400]

W, H = 920, 330
PW, GAP = 420, 40  # panel width, gap between panels
L, T, B = 44, 34, 40  # left / top / bottom margins inside a panel
Y0, Y1 = 30, 100  # y domain, percent


def x_of(n, ox):
    lo, hi = math.log(SIZES[0]), math.log(SIZES[-1])
    return ox + L + 10 + (math.log(n) - lo) / (hi - lo) * (PW - L - 22)


def y_of(v):
    return T + (Y1 - v) / (Y1 - Y0) * (H - T - B)


def svg(data) -> list[str]:
    out = [
        f'<svg class="lc-svg" viewBox="0 0 {W} {H}" role="img" aria-labelledby="lcTitle lcDesc">',
        '<title id="lcTitle">Routing accuracy vs. labeled examples per category</title>',
        '<desc id="lcDesc">Two panels. On public test prompts, logistic regression and the MLP lead at every size, '
        "reaching about 93%; XGBoost catches up by 400 examples; cosine similarity trails at 84%. "
        "On hand-written prompts every model plateaus near 70%.</desc>",
    ]
    for p, (key, title) in enumerate(TESTS):
        ox = p * (PW + GAP)
        out.append('<g class="lc-panel">')
        out.append(f'<text class="lc-title" x="{ox + L}" y="16">{title}</text>')
        for v in (40, 60, 80, 100):
            y = y_of(v)
            out.append(f'<line class="lc-grid" x1="{ox + L}" x2="{ox + PW}" y1="{y:.1f}" y2="{y:.1f}"/>')
            out.append(f'<text class="lc-tick" x="{ox + L - 8}" y="{y + 4:.1f}" text-anchor="end">{v}%</text>')
        yb = y_of(Y0)
        out.append(f'<line class="lc-axis" x1="{ox + L}" x2="{ox + PW}" y1="{yb:.1f}" y2="{yb:.1f}"/>')
        for n in SIZES:
            out.append(f'<text class="lc-tick" x="{x_of(n, ox):.1f}" y="{yb + 17:.1f}" text-anchor="middle">{n}</text>')
        x12 = x_of(12, ox)
        out.append(f'<line class="lc-ref" x1="{x12:.1f}" x2="{x12:.1f}" y1="{T - 6}" y2="{yb:.1f}"/>')
        out.append(f'<text class="lc-note" x="{x12 + 5:.1f}" y="{T + 15}">routes.yaml size</text>')
        # bands first, so every line draws on top of every band
        for name, var in SERIES:
            pts = data[name][key]
            up = " ".join(f"{x_of(q['n'], ox):.1f},{y_of(q['max'] * 100):.1f}" for q in pts)
            down = " ".join(f"{x_of(q['n'], ox):.1f},{y_of(q['min'] * 100):.1f}" for q in reversed(pts))
            out.append(f'<polygon class="lc-band" style="fill:var(--{var})" points="{up} {down}"/>')
        for name, var in SERIES:
            pts = data[name][key]
            line = " ".join(f"{x_of(q['n'], ox):.1f},{y_of(q['mean'] * 100):.1f}" for q in pts)
            out.append(f'<polyline class="lc-line" style="stroke:var(--{var})" points="{line}"/>')
            for q in pts:
                out.append(
                    f'<circle class="lc-dot" style="fill:var(--{var})" cx="{x_of(q["n"], ox):.1f}" '
                    f'cy="{y_of(q["mean"] * 100):.1f}" r="4"><title>{name} · {q["n"]}/category · '
                    f'{q["mean"] * 100:.1f}% (range {q["min"] * 100:.1f}–{q["max"] * 100:.1f})</title></circle>'
                )
        out.append("</g>")
    out.append(
        f'<text class="lc-tick" x="{W / 2}" y="{H - 4}" text-anchor="middle">labeled examples per category (log scale)</text>'
    )
    out.append("</svg>")
    return out


def table(data) -> list[str]:
    """Table view: needed because some series colors are under 3:1 contrast on the light theme."""
    out = ['<details class="lc-table"><summary>show as table</summary><div class="bom-wrap"><table class="bom"><thead><tr><th>examples / category</th>']
    out += [f"<th>{name}<br>public &middot; hand-written</th>" for name, _ in SERIES]
    out.append("</tr></thead><tbody>")
    for i, n in enumerate(SIZES):
        cells = "".join(
            f'<td class="crate">{data[name][TESTS[0][0]][i]["mean"] * 100:.1f}% &middot; '
            f'{data[name][TESTS[1][0]][i]["mean"] * 100:.1f}%</td>'
            for name, _ in SERIES
        )
        out.append(f'<tr><td class="crate">{n}</td>{cells}</tr>')
    out.append("</tbody></table></div></details>")
    return out


def main() -> None:
    if not DATA.exists():
        raise SystemExit(f"{DATA} not found: run eval/learning_curve.py first")
    data = json.loads(DATA.read_text(encoding="utf-8"))
    block = "\n".join(
        ["<!-- learning-curve:start (generated by eval/site_chart.py) -->", *svg(data), *table(data), "<!-- learning-curve:end -->"]
    )
    page = PAGE.read_text(encoding="utf-8")
    pattern = re.compile(r"<!-- learning-curve:start.*?<!-- learning-curve:end -->", re.S)
    if len(pattern.findall(page)) != 1:
        raise SystemExit("docs/index.html must contain exactly one learning-curve:start/end marker pair")
    PAGE.write_text(pattern.sub(lambda _: block, page), encoding="utf-8", newline="")
    print(f"updated learning-curve chart in {PAGE}")


if __name__ == "__main__":
    main()

"""Render the README figure directly from the replication file using only the stdlib."""

import json
import random
from pathlib import Path
from statistics import fmean
from xml.sax.saxutils import escape


def contrasts(data: dict) -> list[tuple[int, float, float, float]]:
    """Percentile intervals resample whole paired batches of ten tasks."""
    result = []
    for budget in data["design"]["budgets"]:
        if budget <= 10 or budget == 30:
            continue
        rows = {
            (r["seed"], r["policy"]): r["quality"]
            for r in data["per_seed"]
            if r["budget"] == budget
        }
        differences = [
            100 * (rows[i, "adaptive"] - rows[i, "round_robin"])
            for i in data["design"]["seeds"]
        ]
        rng = random.Random(701 + budget)
        draws = sorted(fmean(rng.choices(differences, k=len(differences))) for _ in range(4000))
        result.append((budget, fmean(differences), draws[100], draws[3899]))
    return result


def render(data: dict) -> str:
    rows = contrasts(data)
    if len(rows) != 4:
        raise ValueError("expected the four intermediate budgets in the replication study")
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 350" width="920" height="350" role="img" aria-labelledby="title desc">',
        '<title id="title">Adaptive search versus round robin</title>',
        '<desc id="desc">Differences in held-out quality for four trial budgets. Positive means adaptive wins on average.</desc>',
        '<rect width="920" height="350" rx="16" fill="#102637"/>',
        '<g font-family="system-ui, sans-serif">',
    ]

    def text(x, y, value, size=15, fill="#bed2df", weight=450, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
            f'fill="{fill}" text-anchor="{anchor}">{escape(str(value))}</text>'
        )

    def line(x1, y1, x2, y2, color, width=1):
        svg.append(
            f'<line x1="{x1:.2f}" y1="{y1}" x2="{x2:.2f}" y2="{y2}" '
            f'stroke="{color}" stroke-width="{width}"/>'
        )

    def x(points):
        return 304 + points * 149

    text(32, 39, "When does prioritizing weaker tasks help?", 25, "#ffffff", 680)
    text(32, 68, "Adaptive minus round robin   /   held-out quality in percentage points", 16)
    text(32, 111, "TRIALS", 12, weight=700)
    text(878, 111, "MEAN", 12, weight=700, anchor="end")
    for tick in (-1, 0, 1, 2, 3):
        line(x(tick), 126, x(tick), 293, "#91a6b6" if tick == 0 else "#2b4758", 1.5)
        text(x(tick), 111, f"{tick:+d}" if tick else "0", 15, anchor="middle")
    for i, (budget, mean, lo, hi) in enumerate(rows):
        y = 144 + 44 * i
        accent = "#76e1be" if mean >= 0 else "#ffbb79"
        text(49, y + 6, budget, 18, "#ffffff", 600, "middle")
        line(x(lo), y, x(hi), y, accent, 3)
        for end in (lo, hi):
            line(x(end), y - 6, x(end), y + 6, accent, 2)
        svg.append(
            f'<circle cx="{x(mean):.2f}" cy="{y}" r="7" fill="{accent}" stroke="#102637" stroke-width="2"/>'
        )
        text(878, y + 6, f"{mean:+.2f}", 18, accent, 650, "end")
    text(
        32,
        328,
        f"{len(data['design']['seeds'])} paired seeds   /   dots show means   /   bars show 95% bootstrap intervals",
        14,
    )
    svg.append("</g></svg>")
    return "\n".join(svg) + "\n"


if __name__ == "__main__":
    folder = Path("results")
    data = json.loads((folder / "replication.json").read_text(encoding="utf-8"))
    (folder / "comparison.svg").write_text(render(data), encoding="utf-8", newline="\n")
    for budget, mean, lo, hi in contrasts(data):
        print(f"{budget} trials   {mean:+.3f}   [{lo:+.3f}, {hi:+.3f}]")

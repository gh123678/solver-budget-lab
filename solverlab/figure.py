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


def budget_plot(order: dict, clocks: list) -> str:
    """Make the two controls visually distinct. Each column has its own sample."""
    fixed = {
        row["strategy"]: row["quality"] for row in order["knapsack"] if row["budget"] == 15
    }
    clock = next(c for c in clocks if c["family"] == "knapsack" and c["budget_ns"] == 400000)
    timed = {s["strategy"]: s["quality_median"] for s in clock["summary"]}
    labels = {
        "round_robin": "Round robin",
        "adaptive": "Weakest first",
        "layered": "Layered",
        "sorted_first": "Density first",
        "search_first": "Search first",
    }
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="980" height="470" '
        'viewBox="0 0 980 470" role="img" aria-labelledby="title desc">',
        '<title id="title">Knapsack performance under two budget rules</title>',
        '<desc id="desc">'
        + escape(
            " ".join(
                f"{label} scores {100 * fixed[k]:.2f} with fifteen trials and "
                f"{100 * timed[k]:.2f} with a 0.4 millisecond limit."
                for k, label in labels.items()
            )
        )
        + "</desc>",
        '<rect width="980" height="470" rx="16" fill="#102637"/>',
        '<g font-family="system-ui, sans-serif">',
    ]

    def text(x, y, value, size=16, color="#c3d6e2", weight=450, right=False):
        anchor = "end" if right else "start"
        svg.append(
            f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
            f'font-weight="{weight}" text-anchor="{anchor}">{escape(value)}</text>'
        )

    white = "#f7fbff"
    text(36, 48, "Which strategy leads when the budget changes?", 29, white, 700)
    text(
        36,
        80,
        "0/1 knapsack    /    Held-out quality out of 100    /    Uncovered tasks score zero",
        17,
    )
    text(36, 138, "STRATEGY", 13, weight=700)
    for left, title, tint in (
        (240, "15 trials", "#7ce4c4"),
        (610, "0.4 ms per run", "#ffc17d"),
    ):
        text(left, 139, title, 21, tint, 680)
    svg.append('<path d="M36 158H944 M36 390H944" stroke="#395364"/>')
    for i, (name, label) in enumerate(labels.items()):
        y = 187 + 45 * i
        text(36, y + 6, label, 18, white, 540)
        for left, values, tint in ((240, fixed, "#7ce4c4"), (610, timed, "#ffc17d")):
            leader = values[name] == max(values.values())
            color = tint if leader else "#90aabb"
            width = values[name] * 238
            svg.append(
                f'<rect x="{left}" y="{y - 7}" width="238" height="14" rx="4" fill="#274455"/>'
            )
            svg.append(
                f'<rect x="{left}" y="{y - 7}" width="{width:.2f}" height="14" '
                f'rx="4" fill="{color}"/>'
            )
            text(
                left + 322,
                y + 6,
                f"{100 * values[name]:.2f}",
                18,
                tint if leader else white,
                720 if leader else 480,
                True,
            )
    text(
        36,
        422,
        f"Trials use means over {len(order['seeds'])} seeds. Timed scores use the median of "
        f"{clock['repeats']} repeats over {clock['seeds']} other seeds.",
        15,
    )
    text(
        36,
        447,
        "The leading strategy in each column is highlighted. Timing depends on the machine.",
        15,
    )
    return "\n".join(svg + ["</g></svg>"]) + "\n"


if __name__ == "__main__":
    folder = Path("results")
    data = json.loads((folder / "replication.json").read_text(encoding="utf-8"))
    (folder / "comparison.svg").write_text(render(data), encoding="utf-8", newline="\n")
    order = json.loads((folder / "order.json").read_bytes())
    timing = json.loads((folder / "timing.json").read_bytes())
    (folder / "budget.svg").write_text(
        budget_plot(order, timing), encoding="utf-8", newline="\n"
    )
    for budget, mean, lo, hi in contrasts(data):
        print(f"{budget} trials   {mean:+.3f}   [{lo:+.3f}, {hi:+.3f}]")

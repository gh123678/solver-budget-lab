"""Exploratory controls for candidate order and actual elapsed time."""

import argparse
import json
from functools import cache
from pathlib import Path
from statistics import fmean

from .experiment import family, freeze, holdout_score, summarize_selection
from .timing import STRATEGIES, benchmark, replay, strategy

ORDER_BUDGETS = (10, 15, 20)
TIME_US = (400, 1000, 2500)
FAMILIES = ("scheduling", "knapsack")


def fixed_order_comparison(problem, seed):
    """Reorder the same portfolio. Finish all trials before generating any test inputs."""
    domain = family(problem)
    specs = domain.profiles(seed)
    dev = domain.draw(seed, specs, "dev")
    frozen = {}
    for name in STRATEGIES:
        variant, policy = strategy(domain, name)
        snapshots = freeze(variant, dev, ORDER_BUDGETS, (policy,), ())
        for b in ORDER_BUDGETS:
            frozen[b, name] = snapshots[b, policy]
    test = domain.draw(seed, specs, "test")
    targets = tuple(tuple(map(domain.exact, batch)) for batch in test)

    @cache
    def measure(i, winner):
        return holdout_score(domain, test[i], targets[i], winner)

    return {
        key: summarize_selection(states, measure)["quality"] for key, states in frozen.items()
    }


def order_study():
    seeds = range(3000, 3100)
    result = {"seeds": list(seeds), "budgets": list(ORDER_BUDGETS)}
    for problem in FAMILIES:
        batches = [fixed_order_comparison(problem, seed) for seed in seeds]
        records = []
        for b in ORDER_BUDGETS:
            for name in STRATEGIES:
                values = [x[b, name] for x in batches]
                records.append(
                    {
                        "budget": b,
                        "strategy": name,
                        "quality": round(fmean(values), 8),
                        "by_seed": [round(x, 8) for x in values],
                    }
                )
        result[problem] = records
    return result


def save(path, data, *, compact=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as output:
        json.dump(data, output, indent=None if compact else 2, allow_nan=False)
        output.write("\n")


def clock_study(folder):
    """Save complete traces locally. Summaries are portable, clock values are not."""
    folder.mkdir(parents=True, exist_ok=False)
    results = []
    for problem in FAMILIES:
        for us in TIME_US:
            report = benchmark(problem, 4000, 40, 5, us * 1000)
            path = folder / f"{problem}-{us}.json"
            save(path, report, compact=True)
            replay(json.loads(path.read_bytes()))
            results.append({k: v for k, v in report.items() if k != "runs"})
            print(f"Replayed {problem}, {us} us, {len(report['runs'])} runs.", flush=True)
            for row in report["summary"]:
                print(
                    f"{row['strategy']:<14} {100 * row['quality_median']:6.2f} points "
                    f"{row['mean_covered']:5.2f} covered {row['mean_attempts']:5.2f} trials"
                )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clock-dir", type=Path, help="record each timed run in a new folder")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check", type=Path, help="compare the deterministic order study")
    group.add_argument("--out", type=Path, help="create a new summary file")
    args = parser.parse_args()
    if args.clock_dir and args.check:
        parser.error("use solverlab.timing --replay with individual clock logs")
    if args.out and args.out.exists():
        parser.error("output already exists")
    if args.clock_dir:
        if args.clock_dir.exists():
            parser.error("provide an unused folder")
        data = clock_study(args.clock_dir)
    else:
        data = order_study()
        for problem in FAMILIES:
            for row in data[problem]:
                print(
                    f"{problem:<12} {row['budget']:>2} {row['strategy']:<14} {100 * row['quality']:.3f}"
                )
        if args.check:
            if data != json.loads(args.check.read_bytes()):
                raise SystemExit("Order study differs from the reference.")
            print("Reference reproduced.")
    if args.out:
        save(args.out, data)


if __name__ == "__main__":
    main()

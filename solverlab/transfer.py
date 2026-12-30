"""Reproduce the fixed transfer protocol. All intervals resample paired seeds."""

import argparse
import json
import random
from pathlib import Path
from statistics import fmean

from .experiment import BUDGETS, DEV_SIZE, TASKS, TEST_SIZE, study
from .workflow import ALL_POLICIES

START = 1000
SEEDS = 200
DRAWS = 4000


def interval(differences: list[float], budget: int) -> list[float]:
    """Return pointwise 95% limits in ratio units, using the stored per-seed values."""
    if not differences:
        raise ValueError("empty comparison")
    if min(differences) == max(differences):
        return [round(differences[0], 8)] * 2
    rng = random.Random(701 + budget)
    draws = sorted(fmean(rng.choices(differences, k=len(differences))) for _ in range(DRAWS))
    return [round(draws[index], 8) for index in (100, 3899)]


def compress(data: dict) -> dict:
    """All arrays use the same seed order. Retain raw comparisons without repeating keys."""
    seeds = data["design"]["seeds"]
    rows = {(r["budget"], r["policy"], r["seed"]): r for r in data["per_seed"]}
    paired = {(r["budget"], r["policy"]): r for r in data["paired_against_round_robin"]}
    records = []
    for summary in data["summary"]:
        b, policy = summary["budget"], summary["policy"]
        sample = [rows[b, policy, seed] for seed in seeds]
        record = {**summary}
        for key in ("quality", "covered", "covered_quality"):
            series = [r[key] for r in sample]
            if key == "covered_quality" and all(r["covered"] == TASKS for r in sample):
                continue  # identical to quality
            record[key + "_by_seed"] = series[0] if len(set(series)) == 1 else series
        if (b, policy) in paired:
            diff = [r["quality"] - rows[b, "round_robin", r["seed"]]["quality"] for r in sample]
            delta = paired[b, policy]
            record["against_round_robin"] = {
                k: delta[k] for k in ("mean_difference", "wins", "ties", "losses")
            }
            record["against_round_robin"]["interval"] = interval(diff, b)
        records.append(record)
    return {"methods": data["design"]["methods"], "records": records}


def transfer() -> dict:
    results = {}
    for problem in ("scheduling", "knapsack"):
        batch = study(SEEDS, BUDGETS, START, problem=problem, policies=ALL_POLICIES)
        results[problem] = compress(batch)
    return {
        "design": {
            "seeds": list(range(START, START + SEEDS)),
            "tasks_per_seed": TASKS,
            "dev_per_task": DEV_SIZE,
            "test_per_task": TEST_SIZE,
            "budgets": list(BUDGETS),
            "policies": list(ALL_POLICIES),
            "recovery_fractions": batch["design"]["recovery_fractions"],
            "calibration_trials": 600,
            "bootstrap_draws": DRAWS,
            "primary": ["knapsack", 15, "layered", "round_robin"],
        },
        **results,
    }


def display(data: dict) -> None:
    for problem in ("scheduling", "knapsack"):
        print(f"{problem}     " + " ".join(f"{p:>12}" for p in ALL_POLICIES))
        records = {(r["budget"], r["policy"]): r for r in data[problem]["records"]}
        for b in data["design"]["budgets"]:
            means = (records[b, p]["quality"] for p in ALL_POLICIES)
            print(f"{b:>3} trials   " + " ".join(f"{100 * v:>12.3f}" for v in means))
        for policy in ("adaptive", "layered", "calibrated"):
            row = records[15, policy]["against_round_robin"]
            lo, hi = row["interval"]
            print(
                f"15 trials {policy:>12} vs round robin   {100 * row['mean_difference']:+.3f}"
                f" [{100 * lo:+.3f}, {100 * hi:+.3f}]  W/T/L "
                f"{row['wins']}/{row['ties']}/{row['losses']}"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--out", type=Path, help="create a new reference")
    group.add_argument("--check", type=Path, help="compare every stored field")
    args = parser.parse_args()
    if args.out and args.out.exists():
        parser.error("output already exists")
    data = transfer()
    display(data)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(data, f, allow_nan=False, separators=(",", ":"))
            f.write("\n")
    if args.check:
        if json.loads(args.check.read_bytes()) != data:
            raise SystemExit("Transfer data differs from the reference.")
        print("Reference reproduced.")


if __name__ == "__main__":
    main()

"""Run a seeded study or inspect one development trace."""

import argparse
import json
from pathlib import Path

from .experiment import BUDGETS, study, trace
from .workflow import ALL_POLICIES, POLICIES


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=int, choices=range(1, 31), metavar="1..30")
    parser.add_argument("--seeds", type=int, default=20, help="number of paired seeds")
    parser.add_argument("--start", type=int, default=0, help="first seed in the experiment")
    parser.add_argument("--family", choices=("scheduling", "knapsack"), default="scheduling")
    parser.add_argument(
        "--trace", choices=ALL_POLICIES, help="show decisions for the first seed"
    )
    parser.add_argument(
        "--calibrated", action="store_true", help="include the historical policy"
    )
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--out", type=Path, help="write JSON to a new file")
    output.add_argument("--check", type=Path, help="compare with saved JSON")
    args = parser.parse_args()
    if args.seeds < 1 or args.start < 0:
        parser.error("--seeds must be positive and --start nonnegative")
    if args.trace:
        result = trace(args.start, args.budget or 15, args.trace, args.family)
        print("Step  Task   Method      Dev ratio  Decision   Retained")
        for event in result["trials"]:
            decision = "accept" if event["accepted"] else "keep"
            score = "invalid" if event["score"] is None else f"{event['score']:.5f}"
            print(
                f"{event['step']:>4}  {event['task']:>4}   {event['candidate']:<11} "
                f"{score:>8}   {decision:<9}  {event['winner']}"
            )
    else:
        result = study(
            args.seeds,
            (args.budget,) if args.budget else BUDGETS,
            args.start,
            problem=args.family,
            policies=ALL_POLICIES if args.calibrated else POLICIES,
        )
        print(f"Paired seeds: {args.seeds}    Higher is better")
        print("Budget  Policy        Covered   All tasks   Covered only")
        for row in result["summary"]:
            print(
                f"{row['budget']:>6}  {row['policy']:<12}  {row['covered']:>4.1f}/10"
                f"    {row['quality']:.5f}     {row['covered_quality']:.5f}"
            )
    if args.out:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        with args.out.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
    if args.check:
        reference = json.loads(args.check.read_text(encoding="utf-8"))
        if reference != result:
            raise SystemExit("The experiment differs from the saved reference.")
        print("Reference reproduced.")


if __name__ == "__main__":
    main()

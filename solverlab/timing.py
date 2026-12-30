"""Wall-clock comparison for built-in solvers, with a replayable decision log."""

import argparse
import json
import platform
import random
from dataclasses import asdict, replace
from pathlib import Path
from statistics import fmean, median
from time import perf_counter_ns

from . import __version__
from .experiment import development_score, family, holdout_score, summarize_selection
from .workflow import State, choose, update

STRATEGIES = ("round_robin", "adaptive", "layered", "sorted_first", "search_first")


def strategy(domain, name):
    """Extra controls reorder the same methods while retaining the round-robin queue."""
    if name not in STRATEGIES:
        raise ValueError(f"unknown strategy {name}")
    if name in ("sorted_first", "search_first"):
        order = (1, 2, 0) if name == "sorted_first" else (2, 1, 0)
        methods = tuple(domain.solvers.items())
        return replace(domain, solvers=dict(methods[i] for i in order)), "round_robin"
    return domain, name


def _measure(domain, batch, method, bounds, deadline, clock):
    """Charge solver and validator separately, including time spent on failed calls."""
    solve_ns = check_ns = 0
    values = []
    solver = domain.solvers[method]
    try:
        for case, bound in zip(batch, bounds, strict=True):
            start = clock()
            if start >= deadline:
                return None, "deadline", solve_ns, check_ns
            try:
                answer = solver(case)
            finally:
                stop = clock()
                solve_ns += stop - start
            if stop >= deadline:
                return None, "deadline", solve_ns, check_ns
            start = clock()
            try:
                actual = domain.validate(case, answer)
            finally:
                check_ns += clock() - start
            values.append(domain.ratio(bound, actual))
    except Exception as exc:
        return None, type(exc).__name__, solve_ns, check_ns
    return fmean(values), None, solve_ns, check_ns


def timed_run(domain, dev, bounds, name, budget_ns, reserve_ns=0, *, clock=perf_counter_ns):
    """Cooperative deadline: an in-flight Python function can finish late, never earn credit."""
    if (
        type(budget_ns) is not int
        or type(reserve_ns) is not int
        or min(budget_ns, reserve_ns) < 0
    ):
        raise ValueError("time allowances must be nonnegative integer nanoseconds")
    if (
        not dev
        or len(dev) != len(bounds)
        or any(
            not batch or len(batch) != len(ref) for batch, ref in zip(dev, bounds, strict=True)
        )
    ):
        raise ValueError("supply development cases and matching bounds")
    domain, policy = strategy(domain, name)
    methods = tuple(domain.solvers)
    states = [State() for _ in dev]
    events = []
    zero = clock()
    deadline = zero + budget_ns
    stop_reason = "exhausted"
    for step in range(1, 1 + len(dev) * len(methods)):
        started = clock()
        if started >= deadline or started + reserve_ns > deadline:
            stop_reason = "reserve" if started < deadline else "deadline"
            break
        task = choose(states, len(methods), policy)
        method = methods[states[task].attempts]
        selected = clock()
        score, error, solve_ns, check_ns = _measure(
            domain, dev[task], method, bounds[task], deadline, clock
        )
        ready = clock()
        if ready >= deadline:
            error, score = "deadline", None
        states[task], event = update(states[task], step, task, method, score, error)
        events.append(
            {
                **vars(event),
                "start_ns": started - zero,
                "ready_ns": ready - zero,
                "choose_ns": selected - started,
                "solve_ns": solve_ns,
                "validate_ns": check_ns,
            }
        )
        if error == "deadline":
            stop_reason = "deadline"
            break
    return {
        "strategy": name,
        "elapsed_ns": clock() - zero,
        "stop": stop_reason,
        "events": events,
        "selection": [asdict(s) for s in states],
    }


def replay_run(domain, dev, record, budget_ns, reserve_ns=0):
    """Check chronology and replay the decisions. Durations themselves are observations."""
    domain, policy = strategy(domain, record["strategy"])
    methods = tuple(domain.solvers)
    states = [State() for _ in dev]
    last = 0
    for step, row in enumerate(record["events"], 1):
        start, ready = row["start_ns"], row["ready_ns"]
        costs = [row[k] for k in ("choose_ns", "solve_ns", "validate_ns")]
        if not (
            last <= start < budget_ns
            and start + reserve_ns <= budget_ns
            and min(costs) >= 0
            and start + sum(costs) <= ready <= record["elapsed_ns"]
        ):
            raise ValueError("invalid event timing")
        task = choose(states, len(methods), policy)
        if task is None:
            raise ValueError("portfolio exhausted")
        method = methods[states[task].attempts]
        if ready >= budget_ns:
            score, error = None, "deadline"
        else:
            try:
                score, error = development_score(domain, dev[task], method), None
            except Exception as exc:
                score, error = None, type(exc).__name__
        states[task], event = update(states[task], step, task, method, score, error)
        if any(row[k] != v for k, v in vars(event).items()):
            raise ValueError(f"event {step} differs from deterministic replay")
        last = ready
    elapsed = record["elapsed_ns"]
    possible = {
        "exhausted": len(record["events"]) == len(dev) * len(methods),
        "deadline": elapsed >= budget_ns,
        "reserve": reserve_ns > 0 and elapsed + reserve_ns > budget_ns,
    }
    if last >= budget_ns and record["stop"] != "deadline":
        raise ValueError("late decisions must stop the search")
    if not possible.get(record["stop"]) or [asdict(s) for s in states] != record["selection"]:
        raise ValueError("invalid stopping condition or final selection")
    return tuple(states)


def _test(domain, states, test, references):
    return summarize_selection(
        states, lambda i, method: holdout_score(domain, test[i], references[i], method)
    )


def summaries(rows, budget_ns):
    """Show run-to-run variation, keeping repeated observations of a seed together."""
    repeats = sorted({r["repeat"] for r in rows})
    output = []
    for name in STRATEGIES:
        sample = [r for r in rows if r["strategy"] == name]
        means = [
            fmean(r["quality"] for r in sample if r["repeat"] == repeat) for repeat in repeats
        ]
        output.append(
            {
                "strategy": name,
                "quality_median": median(means),
                "quality_range": [min(means), max(means)],
                "quality_by_repeat": means,
                "mean_covered_quality": fmean(r["covered_quality"] for r in sample),
                "mean_covered": fmean(r["covered"] for r in sample),
                "mean_attempts": fmean(len(r["events"]) for r in sample),
                "median_elapsed_ns": median(r["elapsed_ns"] for r in sample),
                "max_overrun_ns": max(0, max(r["elapsed_ns"] for r in sample) - budget_ns),
                "median_solver_ns": median(
                    sum(e["solve_ns"] for e in r["events"]) for r in sample
                ),
                "median_validation_ns": median(
                    sum(e["validate_ns"] for e in r["events"]) for r in sample
                ),
                "deadline_rejections": sum(
                    e["error"] == "deadline" for r in sample for e in r["events"]
                ),
            }
        )
    return output


def benchmark(problem, start, seeds, repeats, budget_ns, reserve_ns=0):
    if min(seeds, repeats) < 1 or start < 0:
        raise ValueError("use positive sample sizes and nonnegative seeds")
    domain = family(problem)
    rows = []
    for seed in range(start, start + seeds):
        specs = domain.profiles(seed)
        dev = domain.draw(seed, specs, "dev")
        prep = perf_counter_ns()
        bounds = tuple(tuple(map(domain.bound, batch)) for batch in dev)
        prep_ns = perf_counter_ns() - prep
        frozen = []
        for repeat in range(repeats):
            names = list(STRATEGIES)
            random.Random(f"order-{seed}-{repeat}").shuffle(names)
            for name in names:
                run = timed_run(domain, dev, bounds, name, budget_ns, reserve_ns)
                frozen.append({"seed": seed, "repeat": repeat, **run})
        test = domain.draw(seed, specs, "test")
        ref = perf_counter_ns()
        targets = tuple(tuple(map(domain.exact, batch)) for batch in test)
        ref_ns = perf_counter_ns() - ref
        for row in frozen:
            states = tuple(State(**s) for s in row["selection"])
            before = perf_counter_ns()
            metrics = _test(domain, states, test, targets)
            rows.append(
                {
                    **row,
                    **metrics,
                    "holdout_ns": perf_counter_ns() - before,
                    "shared_bound_ns": prep_ns,
                    "shared_reference_ns": ref_ns,
                }
            )
    return {
        "version": __version__,
        "python": platform.python_version(),
        "family": problem,
        "start": start,
        "seeds": seeds,
        "repeats": repeats,
        "budget_ns": budget_ns,
        "reserve_ns": reserve_ns,
        "summary": summaries(rows, budget_ns),
        "runs": rows,
    }


def replay(report):
    domain = family(report["family"])
    if report["version"] != __version__:
        raise ValueError("use the recording's package version for replay")
    pending = {
        (s, r, m)
        for s in range(report["start"], report["start"] + report["seeds"])
        for r in range(report["repeats"])
        for m in STRATEGIES
    }
    inputs = {}
    frozen = []
    for row in report["runs"]:
        seed = row["seed"]
        key = (seed, row["repeat"], row["strategy"])
        if key not in pending:
            raise ValueError("unexpected or repeated observation")
        pending.remove(key)
        if seed not in inputs:
            inputs[seed] = domain.draw(seed, domain.profiles(seed), "dev")
        states = replay_run(
            domain, inputs[seed], row, report["budget_ns"], report["reserve_ns"]
        )
        frozen.append((row, states))
    if pending:
        raise ValueError("incomplete timing comparison")
    tests = {}
    for row, states in frozen:
        seed = row["seed"]
        if seed not in tests:
            test = domain.draw(seed, domain.profiles(seed), "test")
            tests[seed] = (test, tuple(tuple(map(domain.exact, batch)) for batch in test))
        metrics = _test(domain, states, *tests[seed])
        if any(row[k] != v for k, v in metrics.items()):
            raise ValueError("holdout metrics differ")
    if report["summary"] != summaries(report["runs"], report["budget_ns"]):
        raise ValueError("summary differs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=("scheduling", "knapsack"), default="scheduling")
    parser.add_argument("--budget-us", type=int, default=1000)
    parser.add_argument(
        "--reserve-us", type=int, default=0, help="minimum time to start a trial"
    )
    parser.add_argument("--start", type=int, default=2000)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=5)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--out", type=Path)
    group.add_argument("--replay", type=Path)
    args = parser.parse_args()
    if args.replay:
        report = json.loads(args.replay.read_bytes())
        replay(report)
        print(f"Verified {len(report['runs'])} selections and their holdout metrics.")
        return
    if (
        min(args.start, args.budget_us, args.reserve_us) < 0
        or min(args.seeds, args.repeats) < 1
    ):
        parser.error("invalid time allowance or sample size")
    if args.out and args.out.exists():
        parser.error("output already exists")
    report = benchmark(
        args.family,
        args.start,
        args.seeds,
        args.repeats,
        1000 * args.budget_us,
        1000 * args.reserve_us,
    )
    print("Strategy       Median     Range of repeat means    Attempts    Covered")
    for row in report["summary"]:
        low, high = row["quality_range"]
        print(
            f"{row['strategy']:<14} {row['quality_median'] * 100:>6.2f}     "
            f"{100 * low:>6.2f} - {100 * high:>6.2f}        "
            f"{row['mean_attempts']:>6.2f}      {row['mean_covered']:>6.2f}"
        )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(report, stream, allow_nan=False, separators=(",", ":"))
            stream.write("\n")


if __name__ == "__main__":
    main()

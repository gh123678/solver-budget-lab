import copy
import json
import unittest
from dataclasses import replace
from unittest.mock import patch

from solverlab import experiment, timing
from solverlab.experiment import family
from solverlab.scheduling import Instance
from solverlab.timing import benchmark, replay, replay_run, timed_run


class Clock:
    def __init__(self):
        self.now = 0

    def __call__(self):
        return self.now

    def advance(self, n):
        self.now += n


class TimedTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.dev = ((Instance(2, (4, 4)),),)
        self.bounds = ((4,),)
        self.domain = family("scheduling")

    def solve(self, n, output):
        def f(_):
            self.clock.advance(n)
            return output

        return f

    def compare(self, domain, budget, reserve=0):
        log = timed_run(
            domain, self.dev, self.bounds, "layered", budget, reserve, clock=self.clock
        )
        states = replay_run(domain, self.dev, log, budget, reserve)
        return log, states[0]

    def test_late_improvement_cannot_win(self):
        domain = replace(
            self.domain,
            solvers={"base": self.solve(10, (0, 0)), "slow": self.solve(20, (0, 1))},
        )
        for budget in (25, 30):
            record, winner = self.compare(domain, budget)
            self.assertEqual(winner.winner, "base")
            self.assertEqual(winner.attempts, 2)
            self.assertEqual(record["events"][-1]["error"], "deadline")
            self.assertEqual(record["events"][-1]["solve_ns"], 20)
            self.assertEqual(record["elapsed_ns"], 30)
        self.assertEqual(self.compare(domain, 31)[1].winner, "slow")

    def test_reserve_and_zero_budget(self):
        domain = replace(
            self.domain,
            solvers={"base": self.solve(10, (0, 0)), "retry": self.solve(9, (0, 1))},
        )
        self.assertEqual(self.compare(domain, 0)[0]["events"], [])
        self.assertEqual(self.compare(domain, 19, 10)[0]["stop"], "reserve")
        self.assertEqual(self.compare(domain, 20, 10)[1].winner, "retry")
        self.assertEqual(self.compare(domain, 10, 11)[1].attempts, 0)
        for budget, reserve in ((-1, 0), (1, -1), (1.2, 0), (True, 0)):
            with self.assertRaises(ValueError):
                self.compare(domain, budget, reserve)

    def test_validation_time_and_partial_candidate(self):
        def check(case, solution):
            self.clock.advance(4)
            return self.domain.validate(case, solution)

        domain = replace(self.domain, solvers={"slow": self.solve(6, (0, 1))}, validate=check)
        self.dev = ((self.dev[0][0], self.dev[0][0]),)
        self.bounds = ((4, 4),)
        record, winner = self.compare(domain, 18)
        event = record["events"][0]
        self.assertEqual(event["solve_ns"], 12)
        self.assertEqual(event["validate_ns"], 8)
        self.assertEqual(event["error"], "deadline")
        self.assertIsNone(winner.winner)

    def test_rejected_attempts_are_charged(self):
        def crash(_):
            self.clock.advance(4)
            raise TimeoutError

        domain = replace(
            self.domain,
            solvers={
                "crash": crash,
                "bad": self.solve(5, (-1, 0)),
                "good": self.solve(4, (1, 0)),
            },
        )
        record, state = self.compare(domain, 100)
        self.assertEqual(state.winner, "good")
        self.assertEqual(record["elapsed_ns"], 13)
        self.assertEqual(
            [e["error"] for e in record["events"]], ["TimeoutError", "ValueError", None]
        )

    def test_recording_does_not_cache_calls(self):
        calls = []

        def watch(case):
            calls.append(case)
            return (0, 1)

        domain = replace(self.domain, solvers={"one": watch})
        for _ in range(2):
            timed_run(domain, self.dev, self.bounds, "layered", 100, clock=self.clock)
        self.assertEqual(len(calls), 2)

    def test_deadline_between_solver_and_validator(self):
        ticks = iter([0, 0, 0, 0, 2, 10, 10, 10])
        calls = []

        def validate(case, answer):
            calls.append(case)
            return 4

        domain = replace(self.domain, solvers={"one": self.solve(0, (0, 1))}, validate=validate)
        record = timed_run(domain, self.dev, self.bounds, "layered", 10, clock=ticks.__next__)
        self.assertEqual(record["stop"], "deadline")
        self.assertEqual(record["events"][0]["validate_ns"], 0)
        self.assertFalse(calls)
        self.assertIsNone(replay_run(domain, self.dev, record, 10)[0].winner)

    def test_exact_exhaustion_precedes_later_logging_overhead(self):
        domain = replace(self.domain, solvers={"only": self.solve(1, (0, 1))})
        record, _ = self.compare(domain, 5)
        record["elapsed_ns"] = 10
        replay_run(domain, self.dev, record, 5)
        record["stop"] = "deadline"
        with self.assertRaises(ValueError):
            replay_run(domain, self.dev, record, 5)

    def test_replay_reuses_pure_scores_within_each_seed_only(self):
        report = benchmark("knapsack", 5, 2, 3, 10**9)
        report["runs"].reverse()
        with (
            patch.object(timing, "development_score", wraps=timing.development_score) as dev,
            patch.object(timing, "holdout_score", wraps=timing.holdout_score) as test,
        ):
            replay(report)
        self.assertEqual(dev.call_count, 2 * 10 * 3)
        self.assertLessEqual(test.call_count, 2 * 10 * 3)

    def test_replay_rejects_invalid_clocks_and_changed_shared_costs(self):
        original = benchmark("knapsack", 0, 1, 2, 10**9)
        for field, value in (
            ("holdout_ns", -1),
            ("elapsed_ns", float("inf")),
            ("shared_bound_ns", 0.5),
            ("repeat", False),
            ("shared_reference_ns", original["runs"][0]["shared_reference_ns"] + 1),
        ):
            report = copy.deepcopy(original)
            report["runs"][0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                replay(report)
        for key, bad in (("start_ns", False), ("accepted", 1), ("validate_ns", 0.0)):
            report = copy.deepcopy(original)
            report["runs"][0]["events"][0][key] = bad
            with self.subTest(key=key), self.assertRaises(ValueError):
                replay(report)
        for key in ("seeds", "repeats"):
            report = {**original, key: 10**30}
            with self.assertRaises(ValueError):
                replay(report)

    def test_round_trip_and_independent_metrics(self):
        for problem in ("knapsack", "scheduling"):
            report = benchmark(problem, 2, 2, 2, 10**9)
            copy_log = json.loads(json.dumps(report, allow_nan=False))
            replay(copy_log)
            self.assertEqual(len(copy_log["runs"]), 2 * 2 * len(timing.STRATEGIES))
            for run in copy_log["runs"]:
                self.assertEqual(run["stop"], "exhausted")
                self.assertEqual(len(run["events"]), 30)
                self.assertEqual(run["covered"], 10)
                self.assertGreater(run["shared_reference_ns"], 0)
                self.assertGreater(run["holdout_ns"], 0)
                self.assertEqual(len({(e["task"], e["candidate"]) for e in run["events"]}), 30)

    def test_replay_rejects_changed_events_and_incomplete_studies(self):
        original = benchmark("scheduling", 0, 1, 1, 10**9)
        for key, bad in (
            ("winner", "other"),
            ("ready_ns", -1),
            ("score", -1),
            ("accepted", False),
            ("choose_ns", 10**10),
            ("candidate", "fake"),
        ):
            report = copy.deepcopy(original)
            report["runs"][0]["events"][0][key] = bad
            with self.subTest(key=key), self.assertRaises(ValueError):
                replay(report)
        original["runs"].pop()
        with self.assertRaises(ValueError):
            replay(original)

    def test_holdout_starts_only_after_each_seed_is_frozen(self):
        events = []
        draw = experiment.cases
        timed = timing.timed_run

        def watch(*args):
            events.append(args[-1])
            return draw(*args)

        def run(*args):
            events.append("attempt")
            return timed(*args)

        with patch.object(experiment, "cases", watch), patch.object(timing, "timed_run", run):
            benchmark("scheduling", 1, 1, 3, 0)
        self.assertEqual(
            events, ["dev"] * 10 + ["attempt"] * (3 * len(timing.STRATEGIES)) + ["test"] * 10
        )

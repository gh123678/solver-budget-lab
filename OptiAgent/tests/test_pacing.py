"""Tests for deadline-aware search. No test depends on the speed of this host."""

from copy import deepcopy
from itertools import count
from random import Random
from unittest import TestCase
from unittest.mock import patch

from optiagent import (
    allocation,
    domain,
    evaluate,
    export,
    knapsack,
    model,
    pacing,
    portfolio,
    scheduling,
    search,
    tour,
)
from optiagent.agents import Proposal, State
from optiagent.scenarios import scenario


def graph(n, seed=51):
    rng = Random(seed)
    rows = [[0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i):
            rows[i][j] = rows[j][i] = rng.randint(1, 31)
    return tour.Tour(tuple(map(tuple, rows)))


class ReproducibleActions(TestCase):
    def test_nearest_preserves_ties_over_the_gather_cutoff(self):
        for n in (3, 18, 24, 25, 26, 79, 128):
            for seed in range(5):
                case = graph(n, seed)
                remaining = list(range(1, n))
                expected = [0]
                while remaining:
                    city = min(remaining, key=case.distances[expected[-1]].__getitem__)
                    remaining.remove(city)
                    expected.append(city)
                self.assertEqual(tour.construct(case, "nearest"), tuple(expected))

    def test_quick_balance_never_worsens_longest_first(self):
        rng = Random(114)
        improved = 0
        for _ in range(250):
            n = rng.randrange(1, 129)
            m = rng.randrange(1, 40)
            jobs = tuple(rng.randrange(1, 65) * 100001 for _ in range(n))
            case = scheduling.Instance(m, jobs)
            before = scheduling.makespan(case, scheduling.longest_first(case))
            answer = portfolio.construct(case, "quick_balance")
            after = scheduling.makespan(case, answer)
            self.assertLessEqual(after, before)
            self.assertGreaterEqual(after, case.lower_bound)
            improved += after < before
        self.assertGreater(improved, 0)
        with self.assertRaises(ValueError):
            portfolio.construct(knapsack.Bag(5, ((1, 1),)), "quick_balance")

    def test_short_moves_validate_the_saved_count(self):
        case = graph(50)
        start = tuple(range(50))
        for n in (0, -1, 9, False, 1.5):
            with self.assertRaises(ValueError):
                tour.improve(case, start, "short_polish", n)
        for n in range(1, 9):
            after = tour.improve(case, start, "short_polish", n)
            self.assertLessEqual(tour.length(case, after), tour.length(case, start))

    def test_large_time_limit_does_not_change_the_plan(self):
        sample = scenario("probe", 510, "short_runs")
        for mode in allocation.ALLOCATORS:

            def run(t, mode=mode):
                result = search.run(
                    deepcopy(sample),
                    None,
                    mode=mode,
                    budget=21,
                    time_ms=t,
                    clock=count(0, 1000).__next__,
                )
                result.checked()
                self.assertEqual(result.deferred, 0)
                return [(e["task"], e["operation"], e["best"]) for e in result.trace]

            self.assertEqual(run(None), run(10000))


class PacingTests(TestCase):
    def test_early_route_uses_valid_unit_bound_and_replays(self):
        a = domain.Task("a", graph(86))
        b = domain.Task("b", graph(83))
        output = search.run(
            (a, b), None, mode="learned", budget=2, time_ms=0.6, clock=count(0, 1000).__next__
        )
        self.assertTrue(all(r["bound_used"] == "unit_edges" for r in output.trace))
        for state in output.states:
            self.assertFalse(state.quick_route)
            self.assertNotIn("_twice_bound", vars(state.case))
            self.assertNotIn("outgoing_bound", vars(state.case))
            self.assertGreaterEqual(state.best, len(state.case.distances))
        output.checked()
        for state in output.states:
            self.assertEqual(state.limit, state.case.lower_bound)

    def test_only_affordable_work_is_charged(self):
        a = domain.Task("tiny", scheduling.Instance(2, (4, 3, 1)))
        b = domain.Task("large", graph(128))
        c = domain.Task("bag", knapsack.Bag(4, ((4, 9), (3, 5))))
        with patch.object(tour, "construct", side_effect=AssertionError):
            run = search.run(
                (a, b, c),
                None,
                mode="focus",
                budget=3,
                time_ms=0.055,
                clock=count(0, 1000).__next__,
            ).checked()
        self.assertEqual([r["task"] for r in run.trace], ["tiny", "bag"])
        self.assertEqual(run.stop, "time")
        self.assertIsNone(run.states[1].best)
        self.assertEqual(run.record()["timing"]["deferred"], 1)
        self.assertEqual(run.timing()["overrun_ns"], 0)

    def test_short_polish_count_saved_and_late_answer_not_committed(self):
        task = domain.Task("route", graph(66))
        run = search.run(
            (task,), None, mode="learned", budget=2, time_ms=0.3, clock=count(0, 1000).__next__
        ).checked()
        self.assertEqual([r["operation"] for r in run.trace], ["nearest", "short_polish"])
        e = run.trace[1]
        self.assertTrue(1 <= e["step"] <= 8)
        self.assertEqual(e["verdict"], "accepted")
        self.assertIn("short_polish", export.render(run))
        st = run.states[0]
        before = st.solution, st.best, st.program
        result = search.Judge().trial(
            st, Proposal("refiner", "short_polish", True, 0, 3), 1, iter([0, 2]).__next__
        )
        self.assertEqual(result["verdict"], "late")
        self.assertEqual(before, (st.solution, st.best, st.program))

    def test_medium_schedule_and_accurate_timing_report(self):
        jobs = tuple(Random(821).choices(range(3, 201), k=96))
        task = domain.Task("jobs", scheduling.Instance(24, jobs))
        run = search.run(
            (task,), None, mode="gap", budget=1, time_ms=1, clock=count(0, 1000).__next__
        ).checked()
        self.assertEqual(run.trace[0]["operation"], "quick_balance")
        self.assertIn("quick_balance", export.render(run))
        self.assertEqual(run.timing(), {"limit_ns": 1_000_000, "deferred": 0, "overrun_ns": 0})
        normal = search.run((task,), None, mode="gap", budget=1)
        self.assertNotIn("timing", normal.record())
        run.elapsed_ns += 1_000_000
        self.assertEqual(run.record()["timing"]["overrun_ns"], run.elapsed_ns - 1_000_000)

    def test_causal_rate_updates_are_bounded(self):
        case = domain.Task("a", knapsack.Bag(9, ((5, 12), (4, 10), (6, 15))))
        state = State(case, None)
        timer = pacing.Pace([state])
        action = timer.propose(state, 30_000, lambda: 0)
        self.assertEqual(action.operation, "density")
        self.assertEqual(timer.scale, 1.0)
        timer.observe(10**12)
        self.assertEqual(timer.scale, 1.375)
        self.assertEqual(timer.samples, 1)
        timer.observe(0)
        self.assertEqual(timer.samples, 1)

    def test_single_timed_benchmark_and_idle_clock(self):
        data = evaluate.benchmark(
            model.read_model(),
            count=1,
            time_ms=1000,
            budget=9,
            allocator=allocation.default_allocator(),
        )
        for name, res in data["summary"].items():
            rec = data["records"][0]["runs"][name]
            self.assertEqual(rec["overrun_ns"], max(0, rec["elapsed_ns"] - 10**9))
            self.assertEqual(res["p95_overrun_ms"], round(rec["overrun_ns"] / 1e6, 4))
            self.assertEqual(res["deferred"], rec["deferred"])

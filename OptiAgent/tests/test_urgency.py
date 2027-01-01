"""Pressure-sensitive spending in a batch. The mock clocks do no wall-time testing."""

from itertools import count
from random import Random
from unittest import TestCase
from unittest.mock import patch

from optiagent import allocation, domain, knapsack, pacing, search, tour
from optiagent.agents import Proposal, State


def road(seed, n=60):
    r = Random(seed)
    d = [[0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i):
            d[i][j] = d[j][i] = r.randrange(1, 10000)
    return domain.Task(f"route{seed}", tour.Tour(tuple(map(tuple, d))))


class ShortDeadlineTests(TestCase):
    def test_first_repairs_prefer_the_least_refined_walk(self):
        bases = ("fast_join", "quick_path", "quick_turn", "nearest")

        def first(timer, s, remaining):
            s.quick_route = "unit_edges"
            s.use_bridges = False
            timer.hint = 100_000
            return Proposal("coverage", bases[int(s.task.name[-1])], False, 0.0)

        tasks = tuple(road(i) for i in range(4))
        with patch.object(pacing.Pace, "_start", first):
            r = search.run(
                tasks, None, mode="learned", budget=8, time_ms=20, clock=count(0, 1000).__next__
            ).checked()
        self.assertEqual([e["operation"] for e in r.trace[:4]], list(bases))
        self.assertEqual([e["task"] for e in r.trace[4:]], [t.name for t in tasks[::-1]])
        self.assertTrue(all(e["edit"] for e in r.trace[4:]))
        self.assertTrue(all(len(s.history) == 2 and not s.quick_route for s in r.states))

    def test_no_expensive_scoring_when_even_startup_is_tight(self):
        tasks = tuple(
            domain.Task(str(i), knapsack.Bag(18, ((10, 14), (9, 12), (9, 12))))
            for i in range(4)
        )
        with patch.object(allocation, "features", side_effect=AssertionError):
            r = search.run(
                tasks,
                None,
                mode="learned",
                budget=5,
                time_ms=0.06,
                clock=count(0, 100).__next__,
            ).checked()
        self.assertEqual(r.trace[0]["operation"], "density")
        self.assertAlmostEqual(r.trace[0]["next_priority"], 1 - 14 / 24)
        self.assertTrue(all(v.best for v in r.states))

    def test_full_index_can_be_used_without_enabling_the_ranker(self):
        states = [State(road(i), None) for i in range(5)]
        total = sum(
            full + spare for _, full, spare in map(pacing.hints, (s.case for s in states))
        )
        for extra, expected in ((100_000, "priced_path"), (600_000, "cross_path")):
            timer = pacing.Pace(states, total + extra)
            self.assertFalse(timer.counts)
            opt = timer.propose(states[0], total + extra, lambda: 0)
            self.assertEqual(opt.operation, expected)
            self.assertIsNone(states[0].program)
            self.assertEqual(states[0].history, [])
            self.assertNotIn("_near", vars(states[0].case))

    def test_a_single_task_keeps_its_outgoing_bound(self):
        task = road(1, 108)
        r = search.run(
            (task,), None, mode="learned", budget=2, time_ms=0.45, clock=count(0, 100).__next__
        )
        first = r.trace[0]
        self.assertEqual(first["bound_used"], "outgoing")
        bound = task.case.outgoing_bound
        self.assertAlmostEqual(first["next_priority"], 3 - bound / first["best"])
        r.checked()

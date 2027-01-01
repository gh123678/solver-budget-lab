"""Independent checks on scheduling proofs, starts and replay."""

from itertools import combinations_with_replacement, count
from random import Random
from unittest import TestCase
from unittest.mock import patch

from optiagent import allocation, domain, export, learning, portfolio, search
from optiagent import scheduling as sch


def exact(case):
    # Enumerate all reachable load multisets. Do not call a solver or any bound.
    states = {(0,) * case.machines}
    for duration in case.jobs:
        states = {
            tuple(sorted(loads[:k] + (value + duration,) + loads[k + 1 :]))
            for loads in states
            for k, value in enumerate(loads)
        }
    return min(loads[-1] for loads in states)


class PrefixTests(TestCase):
    def test_bound_is_valid_on_all_small_multisets(self):
        for n in range(1, 8):
            for jobs in combinations_with_replacement((1, 2, 5, 8), n):
                for m in range(1, 5):
                    c = sch.Instance(m, jobs)
                    self.assertLessEqual(c.lower_bound, c.count_bound)
                    self.assertLessEqual(c.count_bound, exact(c), (m, jobs))
                    self.assertEqual(c.count_bound, sch.Instance(m, jobs[::-1]).count_bound)

    def test_prefix_closes_without_filling_or_local_repairs(self):
        c = sch.Instance(2, (6, 6, 6, 1))
        t = domain.Task("three heavy jobs", c)
        self.assertEqual(c.lower_bound, 10)
        self.assertEqual(c.count_bound, 12)
        with (
            patch.object(portfolio, "_subset_fit", side_effect=AssertionError),
            patch.object(sch, "_paired", side_effect=AssertionError),
        ):
            for mode in allocation.ALLOCATORS:
                out = search.run((t,), None, mode=mode, budget=20).checked()
                self.assertEqual(out.stop, "bound")
                self.assertEqual(len(out.trace), 1)
                self.assertEqual(out.states[0].best, 12)
                self.assertEqual(out.record()["results"][0]["bound"], 12)
                self.assertIn("bounded_fit", export.render(out))
            stream = learning.observe(t)
            self.assertEqual(stream.attempts, 1)
            self.assertEqual(stream.observations, ())

    def test_legacy_constructors_and_bounds_remain_available(self):
        c = sch.Instance(2, (6, 6, 6, 1))
        r = search.run((domain.Task("old", c),), None, mode="static", budget=1)
        self.assertEqual(r.trace[0]["operation"], "subset_fit")
        self.assertEqual(r.states[0].full_limit, c.lower_bound)
        self.assertFalse(r.record()["results"][0]["reached_bound"])
        self.assertNotIn("bounded_fit", portfolio.methods(c))
        self.assertNotIn("count_bound", vars(c))
        with self.assertRaises(ValueError):
            portfolio.construct(domain.knapsack.Bag(10, ((2, 7),)), "bounded_fit")

    def test_single_and_many_machines_or_wide_weights(self):
        rng = Random(1731)
        for n in (1, 3, 12, 19, 41, 77, 128):
            for m in (1, 2, 3, 6, 12, 27, 128):
                for scale in (1, 77, 10**9):
                    jobs = tuple(rng.randint(1, scale) for _ in range(n))
                    c = sch.Instance(m, jobs)
                    before = sch.makespan(c, sch.longest_first(c))
                    start = sch.makespan(c, sch.balanced_start(c))
                    answer = portfolio.construct(c, "bounded_fit")
                    best = sch.makespan(c, answer)
                    self.assertLessEqual(start, before)
                    self.assertLessEqual(best, start)
                    self.assertLessEqual(c.count_bound, best)
                    self.assertEqual(answer, portfolio.construct(c, "bounded_fit"))

    def test_tight_deadline_keeps_cheaper_bound(self):
        c = sch.Instance(24, tuple(range(1, 97)))
        t = domain.Task("rushed", c)
        out = search.run(
            (t,), None, mode="learned", budget=1, time_ms=1, clock=count(0, 1000).__next__
        ).checked()
        self.assertEqual(out.trace[0]["operation"], "quick_balance")
        self.assertEqual(out.states[0].limit, c.lower_bound)
        self.assertNotIn("count_bound", vars(c))
        roomy = search.run(
            (t,), None, mode="learned", budget=1, time_ms=1000, clock=count(0, 1000).__next__
        ).checked()
        self.assertEqual(roomy.trace[0]["operation"], "partition_fit")
        self.assertIn("count_bound", vars(c))

    def test_two_for_one_escapes_a_single_swap_stall(self):
        case = sch.Instance(3, (2, 2, 2, 2, 3, 5, 8))
        self.assertEqual(sch.makespan(case, sch.quick_balance(case)), 9)
        improved = sch.balanced_start(case)
        self.assertEqual(sch.makespan(case, improved), 8)
        self.assertEqual(case.count_bound, exact(case))

    def test_old_constructor_stays_available_in_a_tight_batch(self):
        # Both first passes fit, but there is little room for the extra proof.
        a = domain.Task("a", sch.Instance(2, (6, 6, 6, 1)))
        b = domain.Task("b", sch.Instance(2, (7, 7, 7, 1)))
        runs = search.run(
            (a, b), None, mode="recent", budget=2, time_ms=0.5, clock=count(0, 1000).__next__
        ).checked()
        for row, state in zip(runs.trace, runs.states, strict=True):
            self.assertEqual(row["operation"], "subset_fit")
            self.assertEqual(state.full_limit, state.case.lower_bound)
            self.assertNotIn("count_bound", vars(state.case))

    def test_no_bound_is_inferred_from_a_heuristic_stall(self):
        t = domain.Task("plateau", sch.Instance(2, (2, 2, 2, 3, 3)))
        with (
            patch.object(sch, "balanced_start", sch.longest_first),
            patch.object(
                portfolio, "_fill_machine", side_effect=lambda p, order, goal: {order[0]}
            ),
        ):
            result = search.run((t,), None, mode="gap", budget=1).checked()
            self.assertEqual(result.states[0].best, 7)
            self.assertEqual(result.states[0].full_limit, 6)
            self.assertFalse(result.states[0].complete)
            self.assertFalse(result.record()["results"][0]["reached_bound"])

    def test_late_constructor_cannot_spend_more_or_commit(self):
        t = domain.Task("late", sch.Instance(2, (6, 6, 6, 1)))
        state = search.State(t, None, use_counts=True)
        result = search.Judge().trial(
            state, allocation.next_action(state), 1, iter((0, 2)).__next__
        )
        self.assertEqual(result["verdict"], "late")
        self.assertIsNone(state.solution)
        self.assertIsNone(state.best)
        self.assertFalse(state.complete)

"""Bounds, deferred forecasts, and coverage under a simulated deadline."""

from copy import deepcopy
from random import Random
from unittest import TestCase
from unittest.mock import patch

from optiagent import domain, knapsack, model, portfolio, search, tour
from optiagent.agents import Proposal, State


class BranchTests(TestCase):
    def test_certificates_against_independent_tables(self):
        rng = Random(90882)
        completed = 0
        with patch.object(knapsack, "optimum", side_effect=AssertionError):
            for i in range(750):
                cap = rng.randint(3, 160)
                pairs = tuple(
                    (w, w + 1 if i % 3 == 0 else rng.randint(1, 200))
                    for w in rng.choices(range(1, cap + 1), k=rng.randint(1, 64))
                )
                bag = knapsack.Bag(cap, pairs)
                stats = knapsack.BranchStats()
                solution = portfolio.construct(bag, "branch", stats=stats)
                actual = knapsack.value(bag, solution)
                self.assertEqual(stats.profit, actual)
                self.assertLessEqual(stats.expanded, 64)
                self.assertGreaterEqual(
                    actual, knapsack._fill(bag, knapsack.by_density(bag))[0]
                )
                dp = [0] * (cap + 1)
                for w, v in pairs:
                    for j in range(cap, w - 1, -1):
                        dp[j] = max(dp[j], dp[j - w] + v)
                self.assertLessEqual(actual, dp[-1])
                if stats.complete:
                    completed += 1
                    self.assertEqual(actual, dp[-1])
                else:
                    self.assertEqual(stats.expanded, 64)
        self.assertGreater(completed, 100)
        self.assertLess(completed, 750)

    def test_exhaustion_and_completion_are_distinct(self):
        judge = search.Judge()
        action = Proposal("test", "branch", False, 0.0)
        for i, expected, complete in ((0, 250, True), (64, 124, False)):
            state = State(domain.Task("case", domain.synthetic("knapsack", "dev", i)), None)
            result = judge.trial(state, action, None, lambda: 0)
            self.assertEqual(result["verdict"], "accepted")
            self.assertEqual((state.best, state.complete), (expected, complete))
            self.assertLess(state.best, state.limit)
            self.assertFalse(state.exchange_complete)
            self.assertEqual(state.solution, state.program.replay(state.case))
            if not complete:
                self.assertEqual(result["branches"], 64)
                self.assertEqual(knapsack.optimum(state.case), 126)

    def test_late_or_invalid_search_never_closes_a_case(self):
        state = State(domain.Task("x", domain.synthetic("knapsack", "dev", 0)), None)
        action = Proposal("test", "branch", False, 0.0)
        judge = search.Judge()
        result = judge.trial(state, action, 10, iter([2, 11]).__next__)
        self.assertEqual(result["verdict"], "late")
        self.assertFalse(state.complete)

        def bad(case, method, *, stats):
            stats.complete = True
            return (1, 1)

        with patch.object(portfolio, "construct", side_effect=bad):
            result = judge.trial(state, action, None, lambda: 0)
        self.assertEqual(result["verdict"], "rejected")
        self.assertFalse(state.complete)
        self.assertIsNone(state.best)

    def test_large_integer_and_tied_densities_preserve_order(self):
        bag = knapsack.Bag(
            10**9, ((500000000, 500000000), (999999999, 10**9), (500000000, 500000000))
        )
        order = knapsack.by_density(bag)
        self.assertEqual(order, [1, 0, 2])
        order.reverse()
        self.assertEqual(knapsack.by_density(bag), [1, 0, 2])
        self.assertEqual(knapsack.value(bag, knapsack.branch(bag)), 10**9)


class BudgetTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.policy = model.read_model()

    def test_tight_first_pass_charges_each_task_before_repairs(self):
        tasks = domain.batch("dev", 3456)
        with patch.object(search, "predict", side_effect=AssertionError):
            out = search.run(
                tasks, self.policy, mode="D", time_ms=0.001, budget=len(tasks), clock=lambda: 0
            )
        out.checked()
        self.assertEqual([r["task"] for r in out.trace], [t.name for t in tasks])
        self.assertTrue(all(r["actor"] == "coverage" and not r["edit"] for r in out.trace))
        self.assertTrue(all(s.best is not None for s in out.states))

    def test_rushed_route_is_repaired_then_normal_inference_resumes(self):
        task = domain.Task("path", tour.generate(308, True))
        with patch.object(search, "predict", wraps=model.predict) as predicted:
            out = search.run(
                (task,), self.policy, mode="D", budget=4, time_ms=0.001, clock=lambda: 1
            )
        self.assertEqual([r["operation"] for r in out.trace[:2]], ["nearest", "two_opt"])
        self.assertEqual(predicted.call_count, 1)
        self.assertEqual(len(out.trace), 4)
        out.checked()

    def test_ample_time_preserves_standard_decisions(self):
        tasks = domain.batch("dev", 1741)

        def choices(t):
            return [
                (r["task"], r["operation"], r["objective"])
                for r in search.run(
                    deepcopy(tasks),
                    self.policy,
                    mode="D",
                    budget=24,
                    time_ms=t,
                    clock=lambda: 1,
                ).trace
            ]

        self.assertEqual(choices(None), choices(10000))

    def test_deferred_columns_are_snapshots_and_match_eager_means(self):
        policy = deepcopy(self.policy)
        for kind in domain.FAMILIES:
            case = domain.synthetic(kind, "dev", 4123)
            x = domain.library(case).features(case)
            pred = model.predict(case, policy)
            spec = policy["families"][kind]
            leaves = []
            for node in spec["trees"]:
                while isinstance(node, dict):
                    node = node["low" if x[node["feature"]] < node["cut"] else "high"]
                leaves.append(node)
            scores = [sum(c) / len(leaves) for c in zip(*leaves, strict=True)]
            for leaf in leaves:
                leaf[:] = [0.0] * len(leaf)
            n = len(spec["methods"])
            self.assertEqual([-pred.regret[m] for m in spec["methods"]], scores[:n])
            self.assertEqual(list(pred.switch.values()), scores[n : n + n * n])
            self.assertEqual(list(pred.repair.values()), scores[n + n * n :])
            with self.assertRaises(KeyError):
                _ = pred.repair["unknown", "edit"]

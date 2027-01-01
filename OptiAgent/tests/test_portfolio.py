"""Exercise both registered portfolios independently of the planner and trainer."""

from copy import deepcopy
from math import isfinite
from random import Random
from unittest import TestCase
from unittest.mock import patch

from optiagent import knapsack, scheduling
from optiagent.knapsack import Bag
from optiagent.portfolio import (
    construct,
    edits,
    feature_names,
    features,
    improve,
    methods,
)
from optiagent.scheduling import Instance


class PortfolioTests(TestCase):
    def test_all_constructors_and_edits_are_legal_deterministic_and_reference_free(
        self,
    ):
        rng = Random(71471)
        examples = [
            Instance(1, (15,)),
            Instance(6, (1, 2)),
            Instance(3, (8,) * 9),
            Instance(8, tuple(rng.randint(1, 100) for _ in range(128))),
            Bag(5, ((5, 2),)),
            Bag(100, ((1, 1),) * 8),
            Bag(10**9, ((10**9, 10**9), (10**9 - 1, 10**9 - 1))),
            Bag(800, tuple((rng.randint(1, 60), rng.randint(1, 80)) for _ in range(128))),
        ]
        for _ in range(20):
            n = rng.randint(2, 15)
            examples.extend(
                (
                    Instance(rng.randint(1, 5), tuple(rng.randint(2, 42) for _ in range(n))),
                    Bag(
                        25,
                        tuple((rng.randint(1, 24), rng.randint(1, 40)) for _ in range(n)),
                    ),
                )
            )
        with (
            patch.object(scheduling, "optimum", side_effect=AssertionError),
            patch.object(knapsack, "optimum", side_effect=AssertionError),
        ):
            for case in examples:
                with self.subTest(case=case):
                    before = deepcopy(case)
                    fields = feature_names(case)
                    self.assertEqual(len(fields), len(set(fields)))
                    inputs = features(case)
                    self.assertEqual(len(fields), len(inputs))
                    self.assertTrue(all(isfinite(x) and 0 <= x <= 1 for x in inputs))
                    self.assertEqual(len(methods(case)), len(set(methods(case))))
                    self.assertGreaterEqual(len(methods(case)), 4)
                    for method in methods(case):
                        solution = construct(case, method)
                        self.assertEqual(solution, construct(case, method))
                        incumbent = self.quality(case, solution)
                        choices = edits(case, solution, 1)
                        self.assertEqual(len(choices), len(set(choices)))
                        self.assertGreaterEqual(len(choices), 3)
                        for step, edit in enumerate(choices, start=1):
                            refined = improve(case, solution, edit, step)
                            self.assertGreaterEqual(self.quality(case, refined), incumbent)
                            self.assertEqual(refined, improve(case, solution, edit, step))
                    self.assertEqual(case, before)

    @staticmethod
    def quality(case, choice):
        if isinstance(case, Bag):
            return knapsack.value(case, choice)
        return -scheduling.makespan(case, choice)

    def test_bottleneck_priority_and_pairwise_repair(self):
        case = Instance(2, (7, 5, 10, 6, 7, 3, 9))
        current = (0, 1, 1, 0, 0, 1, 1)
        self.assertEqual(methods(case)[0], "longest")
        self.assertEqual(edits(case, current, 1)[0], "move")
        self.assertNotEqual(edits(case, current, 1), edits(case, current, 2))
        for edit in edits(case, current, 1):
            repaired = improve(case, current, edit, 1)
            self.assertLess(scheduling.makespan(case, repaired), 27)
        self.assertEqual(edits(Instance(2, (6, 5)), (0, 1), 1)[0], "swap")

    def test_subset_fill_and_bottleneck_repairs(self):
        case = Instance(3, (19, 23, 15, 18, 21, 16, 6, 13, 21, 10))
        first = construct(case, "longest")
        self.assertEqual(first, scheduling.longest_first(case))
        self.assertEqual(scheduling.makespan(case, first), 56)
        # Early greedy groups hit 55. Trying alternate fills reaches 54 directly.
        proposal = construct(case, "subset_fit")
        self.assertEqual(scheduling.makespan(case, proposal), case.lower_bound)
        old_fill = (1, 0, 0, 2, 1, 0, 2, 1, 2, 2)
        self.assertEqual(scheduling.makespan(case, old_fill), 55)
        final = improve(case, old_fill, "rebalance", 1)
        self.assertEqual(scheduling.makespan(case, final), case.lower_bound)

        # Two machines peak together at 48. Both must change to meet the bound.
        tied = Instance(3, (5, 21, 5, 19, 19, 6, 15, 12, 18, 19))
        plateau = (1, 0, 1, 1, 2, 2, 0, 0, 2, 1)
        self.assertEqual(scheduling.makespan(tied, plateau), 48)
        repaired = improve(tied, plateau, "rebalance", 1)
        self.assertEqual(scheduling.makespan(tied, repaired), 47)

    def test_subset_fill_recovers_after_an_early_group_blocks_another_machine(self):
        durations = (40, 10, 30, 39, 13, 15, 4, 72, 2, 46, 23, 85, 47, 41, 8, 9)
        case = Instance(5, durations)
        with patch.object(scheduling, "optimum", side_effect=AssertionError):
            assignment = construct(case, "subset_fit")
        self.assertLessEqual(scheduling.makespan(case, assignment), 97)
        self.assertEqual(assignment, construct(case, "subset_fit"))

    def test_subset_fill_handles_large_duration_ranges_and_preserves_incumbent(self):
        rng = Random(6634)
        for machines in (2, 7, 39, 109):
            case = Instance(machines, tuple(rng.randint(1, 10**9) for _ in range(128)))
            original = scheduling.longest_first(case)
            initial = construct(case, "subset_fit")
            ceiling = scheduling.makespan(case, original)
            self.assertLessEqual(scheduling.makespan(case, initial), ceiling)
            for step in (1, 5):
                changed = improve(case, initial, "rebalance", step)
                self.assertLessEqual(
                    scheduling.makespan(case, changed), scheduling.makespan(case, initial)
                )
                self.assertEqual(changed, improve(case, initial, "rebalance", step))

    def test_residual_room_and_two_way_exchanges(self):
        case = Bag(10, ((6, 8), (4, 6), (10, 13)))
        self.assertEqual(methods(case)[0], "density")
        self.assertEqual(edits(case, (), 1)[0], "refill")
        self.assertEqual(edits(case, (0, 1), 1)[0], "pair_out")
        self.assertEqual(knapsack.value(case, improve(case, (2,), "pair_in", 1)), 14)
        case = Bag(10, ((6, 8), (4, 6), (10, 17)))
        self.assertEqual(improve(case, (0, 1), "pair_out", 1), (2,))

    def test_invalid_inputs_are_refused(self):
        case = Bag(8, ((7, 2), (7, 8)))
        with self.assertRaises(ValueError):
            construct(case, "longest")
        with self.assertRaises(ValueError):
            improve(case, (0,), "swap", 1)
        with self.assertRaises(ValueError):
            improve(case, (0, 0), "force", 1)
        with self.assertRaises(ValueError):
            edits(case, (0, 1), 2)
        with self.assertRaises(ValueError):
            edits(Instance(1, (4,)), (1,), 1)
        for n in (0, -1, 0.1, False):
            with self.assertRaises(ValueError):
                edits(case, (), n)
        for fn in (feature_names, features, methods):
            with self.assertRaises(TypeError):
                fn(None)

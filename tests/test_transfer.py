import itertools
import random
import unittest
from fractions import Fraction
from unittest.mock import patch

from solverlab import experiment, knapsack
from solverlab.experiment import calibrate, compare, family, holdout_score, study, trace
from solverlab.knapsack import SOLVERS, Bag, density, multi_start, optimum, value
from solverlab.workflow import ALL_POLICIES, State, choose, selections


def exhaustive(bag):
    best = 0
    for mask in itertools.product((False, True), repeat=len(bag.items)):
        items = [p for p, take in zip(bag.items, mask, strict=True) if take]
        if sum(w for w, v in items) <= bag.capacity:
            best = max(best, sum(v for w, v in items))
    return best


class KnapsackTests(unittest.TestCase):
    def test_pruned_starts_match_every_forced_start_including_ties(self):
        rng = random.Random(23918)
        for n in range(1, 27):
            for scale in (1, 10**25):
                for _ in range(10):
                    items = tuple(
                        (rng.randint(1, 12) * scale, rng.randint(1, 8) * scale)
                        for _ in range(n)
                    )
                    bag = Bag(rng.randint(12, 12 + 6 * n) * scale, items)
                    order = sorted(
                        range(n),
                        key=lambda i: Fraction(items[i][1], items[i][0]),
                        reverse=True,
                    )
                    choices = []
                    for first in order:
                        choice = [first]
                        room = bag.capacity - items[first][0]
                        for i in order:
                            if i != first and items[i][0] <= room:
                                room -= items[i][0]
                                choice.append(i)
                        choices.append(tuple(choice))
                    expected = max(choices, key=lambda indices: value(bag, indices))
                    self.assertEqual(multi_start(bag), expected)

    def test_wide_weight_reference_matches_enumeration(self):
        rng = random.Random(173)
        unit = 10**25
        for n in range(1, 10):
            for offset in (0, 1):
                items = tuple(
                    (rng.randint(1, 11) * unit + offset, rng.randint(1, 90)) for _ in range(n)
                )
                for limit in (11, 18, 130):
                    # Some capacities are between multiples of the weight gcd.
                    bag = Bag(limit * unit + unit // 2, items)
                    self.assertEqual(optimum(bag), exhaustive(bag))

    def test_one_unit_improvement_at_the_exact_margin_cutoff(self):
        # The first optimum drops an item at the positive cutoff. The second
        # includes one at the negative cutoff. Both equalities must survive.
        for items, target in (
            (((6, 5), (9, 5), (10, 11), (3, 5), (8, 10)), 16),
            (((2, 8), (7, 3), (11, 4), (10, 3), (12, 6)), 12),
        ):
            for unit in (100, 10**22):
                bag = Bag(13 * unit, tuple((w * unit, v) for w, v in items))
                self.assertEqual(optimum(bag), target)
                self.assertEqual(optimum(bag), exhaustive(bag))

    def test_exact_value_axis_with_wide_coprime_weights(self):
        unit = 10**20
        for scale in (1, 10**24):
            items = (
                (10 * unit + 1, 60 * scale),
                (20 * unit + 1, 100 * scale),
                (30 * unit + 1, 120 * scale),
            )
            bag = Bag(50 * unit + 2, items)
            with patch.object(knapsack, "_sparse_optimum", side_effect=AssertionError):
                self.assertEqual(optimum(bag), 220 * scale)
            self.assertEqual(optimum(bag), exhaustive(bag))
        # Neither coordinate compresses to a small table.
        items = (
            (10 * unit + 1, 60 * unit),
            (20 * unit + 1, 100 * unit + 1),
            (30 * unit + 1, 120 * unit + 2),
        )
        bag = Bag(50 * unit + 2, items)
        self.assertEqual(optimum(bag), exhaustive(bag))

    def test_core_matches_enumeration_without_calling_candidate_methods(self):
        rng = random.Random(71023)
        for n in range(3, 11):
            for _ in range(12):
                items = tuple((rng.randrange(20, 95), rng.randrange(1, 130)) for _ in range(n))
                bag = Bag(rng.randrange(95, 170), items)
                with patch.object(knapsack, "_fill", side_effect=AssertionError):
                    self.assertEqual(optimum(bag), exhaustive(bag))

    def test_capacity_band_matches_every_usable_capacity(self):
        # A poor initial order may widen the core but cannot change the answer.
        items = ((37, 29), (19, 19), (18, 19), (9, 12), (8, 10), (2, 1), (1, 2))
        order = tuple(reversed(range(len(items))))
        with patch.object(knapsack, "by_density", return_value=order):
            for limit in range(max(w for w, _ in items), sum(w for w, _ in items) + 1):
                bag = Bag(limit, items)
                self.assertEqual(optimum(bag), exhaustive(bag))

    def test_density_order_applies_to_both_directions_with_ties(self):
        items = [(1, 2), (2, 3), (2, 4), (8, 9), (3, 3), (2, 4)]
        self.assertEqual(knapsack._density_order(items), [0, 2, 5, 1, 3, 4])
        self.assertEqual(knapsack._density_order(items, reverse=False), [4, 3, 1, 0, 2, 5])

    def test_density_preserves_ties_and_arbitrarily_close_fractions(self):
        rng = random.Random(823)
        n = 10**28
        samples = [((n, n + 1), (n - 1, n), (2, 4), (1, 2), (3, 6))]
        samples.extend(
            tuple((rng.randint(1, 200), rng.randint(1, 1000)) for _ in range(25))
            for _ in range(40)
        )
        for items in samples:
            case = Bag(max(w for w, _ in items), items)
            expected = sorted(
                range(len(items)),
                key=lambda i: Fraction(items[i][1], items[i][0]),
                reverse=True,
            )
            self.assertEqual(knapsack.by_density(case), expected)

    def test_validate_ids_and_capacity(self):
        bag = Bag(5, ((2, 30), (3, 7), (5, 40)))
        self.assertEqual(value(bag, ()), 0)
        self.assertEqual(value(bag, (1, 0)), 37)
        for bad in ((2, 1), (0, 0), (-1,), (3,), (0.0,), (False,), [0], None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                value(bag, bad)

    def test_bad_instances(self):
        for args in [
            (False, ((1, 3),)),
            (0, ((1, 1),)),
            (3, ()),
            (5, ((0, 2),)),
            (4, ((5, 2),)),
            (2, ((1, 0),)),
            (2, ((2, True),)),
        ]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                Bag(*args)

    def test_exact_bound_and_all_methods_against_enumeration(self):
        rng = random.Random(31415)
        for n in range(1, 10):
            for _ in range(8):
                items = tuple((rng.randint(1, 9), rng.randint(1, 20)) for _ in range(n))
                bag = Bag(rng.randint(9, 22), items)
                with self.subTest(bag=bag):
                    ref = exhaustive(bag)
                    self.assertEqual(optimum(bag), ref)
                    self.assertGreaterEqual(bag.upper_bound, ref)
                    for candidate in SOLVERS.values():
                        self.assertLessEqual(value(bag, candidate(bag)), ref)
                    self.assertGreaterEqual(
                        value(bag, multi_start(bag)), value(bag, density(bag))
                    )

    def test_single_item_fallback_and_repeated_use(self):
        bag = Bag(10, ((1, 3), (10, 20)))
        self.assertEqual(density(bag), (1,))
        self.assertEqual(optimum(Bag(9, ((3, 1),))), 1)
        self.assertEqual(bag.upper_bound, 21)

    def test_invalid_test_case_scores_zero_on_that_case_only(self):
        domain = family("knapsack")
        a = Bag(3, ((2, 30),))
        b = Bag(5, ((2, 1), (4, 2)))
        with patch.dict(domain.solvers, {"test": lambda c: (0,) if c is a else (0, 1)}):
            self.assertEqual(holdout_score(domain, (a, b), (30, 2), "test"), 0.5)
            self.assertEqual(holdout_score(domain, (a, b), (30, 2), None), 0)
            with self.assertRaises(AssertionError):
                holdout_score(domain, (a,), (29,), "test")


class TransferTests(unittest.TestCase):
    def test_calibration_sees_only_historical_development(self):
        draws = []
        original = experiment.cases

        def observe(seed, task, profile, split):
            draws.append((seed, task, split))
            return original(seed, task, profile, split)

        with (
            patch.object(experiment, "cases", observe),
            patch.object(experiment, "optimum", side_effect=AssertionError),
        ):
            weights = calibrate()
        self.assertEqual(draws, [(s, t, "dev") for s in range(20) for t in range(10)])
        self.assertTrue(all(0 < w <= 1 for w in weights))

    def test_calibrated_coverage_and_ties(self):
        states = (State(1, "a", 0.81), State(2, "b", 0.8), State())
        self.assertEqual(choose(states, 3, "calibrated", (1, 0.1)), 2)
        self.assertEqual(choose(states[:2], 3, "calibrated", (1, 0.1)), 0)
        self.assertEqual(choose(states[:2], 3, "calibrated", (0, 0)), 0)
        for bad in [(), (0.2,), (1, 2), (0, float("nan"))]:
            with self.assertRaises(ValueError):
                choose(states, 3, "calibrated", bad)

    def test_knapsack_freezes_all_policies_before_test_generation(self):
        phases = []
        generate = knapsack.cases
        original = experiment.selections

        def draw(seed, task, profile, split):
            phases.append(split)
            return generate(seed, task, profile, split)

        def observed(*args):
            yield from original(*args)
            phases.append(args[3])

        weights = calibrate()
        with (
            patch.object(knapsack, "cases", draw),
            patch.object(experiment, "selections", observed),
        ):
            compare(50, (10, 15), problem="knapsack", policies=ALL_POLICIES, weights=weights)
        self.assertEqual(phases, ["dev"] * 10 + list(ALL_POLICIES) + ["test"] * 10)

    def test_decision_paths_and_full_pass_invariants(self):
        for problem in ("knapsack", "scheduling"):
            rows = study(2, (0, 5, 10, 15, 20, 30), problem=problem, policies=ALL_POLICIES)
            for seed in (0, 1):
                index = {
                    (r["policy"], r["budget"]): r for r in rows["per_seed"] if r["seed"] == seed
                }
                for policy in ALL_POLICIES:
                    self.assertEqual(index[policy, 0]["quality"], 0)
                    self.assertEqual(
                        index[policy, 5]["covered"], 2 if policy == "serial" else 5
                    )
                    self.assertEqual(
                        index[policy, 30]["quality"], index["round_robin", 30]["quality"]
                    )
                    if policy != "serial":
                        self.assertEqual(
                            index[policy, 10]["quality"], index["round_robin", 10]["quality"]
                        )
                    self.assertEqual(
                        index["round_robin", 20]["quality"], index["layered", 20]["quality"]
                    )
                    events = trace(seed, 30, policy, problem)["trials"]
                    self.assertTrue(all(t["error"] is None for t in events))

    def test_valid_zero_score_and_invalid_budget(self):
        frozen = list(selections(1, ("none",), 1, "serial", lambda *_: 0.0))
        self.assertEqual(frozen[0][0][0].winner, "none")
        for budgets in ((), (0, 0), (True,), (12, 31), (-2, 2)):
            with self.assertRaises(ValueError):
                compare(4, budgets)

    def test_trace_requires_no_reference(self):
        with patch.object(knapsack, "optimum", side_effect=AssertionError):
            self.assertEqual(len(trace(0, 15, "layered", "knapsack")["trials"]), 15)

"""Value, proof, work bounds, and replay for the ranked packing action."""

from itertools import combinations_with_replacement, product
from random import Random
from unittest import TestCase
from unittest.mock import patch

from optiagent import allocation, export, knapsack, packing, search
from optiagent.scenarios import scenario


def priced(i, name):
    return next(t for t in scenario("probe", i, "pricing") if t.name == name)


class PackingTests(TestCase):
    def test_intermediate_weights_survive_a_full_first_group(self):
        # 3+3+4 already fills the bag before processing the 5. But a 5 is
        # needed to pair with the higher density item in the second group.
        b = knapsack.Bag(10, ((3, 3), (3, 3), (4, 4), (5, 5), (5, 10)))
        stats = packing.Effort()
        winner = packing.exchange(b, (0, 1, 2), stats)
        self.assertEqual(set(winner), {3, 4})
        self.assertEqual(stats.method, "two_densities")
        self.assertEqual(stats.optimum, 15)

    def test_multisets_against_all_subsets(self):
        choices = ((2, 3), (4, 6), (6, 9), (3, 5), (6, 10), (1, 7))
        for items in combinations_with_replacement(choices, 5):
            outcomes = [
                (
                    sum(w * f for (w, v), f in zip(items, z, strict=True)),
                    sum(v * f for (w, v), f in zip(items, z, strict=True)),
                )
                for z in product((0, 1), repeat=5)
            ]
            for cap in range(max(w for w, v in items), sum(w for w, v in items) + 1):
                b = knapsack.Bag(cap, items)
                y = max(v for w, v in outcomes if w <= cap)
                stats = packing.Effort()
                answer = packing.exchange(b, (0,), stats)
                self.assertEqual(knapsack.value(b, answer), y)
                self.assertEqual(stats.optimum, y)

    def test_oversize_weights_fall_back_without_allocating_a_huge_table(self):
        values = tuple((10**15 + i, 10**15 + i) for i in range(22))
        case = knapsack.Bag(7 * 10**15 + 110, values)
        self.assertIsNone(packing._proportional(case))
        stats = packing.Effort()
        choice = packing.exchange(case, (), stats)
        self.assertGreater(knapsack.value(case, choice), 0)
        self.assertEqual(stats.method, "window")
        self.assertEqual(stats.variables, packing.WINDOW)
        self.assertLessEqual(stats.subsets, 1024)
        self.assertIsNone(stats.optimum)
        self.assertLess(knapsack.value(case, choice), case.capacity)
        tight = knapsack.Bag(7 * 10**15 + 45, values)
        result = packing.exchange(tight, (), stats)
        self.assertEqual(stats.optimum, knapsack.value(tight, result))
        self.assertEqual(stats.optimum, tight.capacity)

    def test_half_subset_join_matches_direct_combinations_and_threshold(self):
        r = Random(912)
        for n in range(1, 12):
            items = tuple((r.randint(1, 10), r.randrange(1, 10**16)) for _ in range(n))
            cap = sum(w for w, v in items) // 2
            truth = max(
                sum(v * f for (w, v), f in zip(items, z, strict=True))
                for z in product((0, 1), repeat=n)
                if sum(w * f for (w, v), f in zip(items, z, strict=True)) <= cap
            )
            value, mask, effort = packing._join(items, list(range(n)), cap, 0)
            self.assertEqual(value, truth)
            if truth > 0:
                taken = [items[i] for i in range(n) if mask >> i & 1]
                self.assertLessEqual(sum(w for w, v in taken), cap)
                self.assertEqual(sum(v for w, v in taken), truth)
            self.assertLessEqual(effort, 2048)
            self.assertEqual(packing._join(items, list(range(n)), cap, truth)[0], truth)

    def test_no_overclaim_on_bounded_windows(self):
        r = Random(216)
        for n in range(20, 72):
            b = knapsack.Bag(
                215, tuple((r.randint(1, 46), r.randint(1, 103)) for _ in range(n))
            )
            inc = knapsack.density(b)
            optimum = knapsack.optimum(b)
            stats = packing.Effort()
            trial = packing.exchange(b, inc, stats)
            actual = knapsack.value(b, trial)
            self.assertLessEqual(knapsack.value(b, inc), actual)
            self.assertLessEqual(actual, optimum)
            if stats.optimum is not None:
                self.assertEqual(stats.optimum, actual)
                self.assertEqual(actual, optimum)
            if stats.exhausted:
                self.assertEqual(packing.exchange(b, trial), trial)

    def test_only_paid_work_and_no_reference_calls(self):
        t = priced(0, "knapsack-2")
        with patch.object(packing, "exchange", side_effect=AssertionError):
            state = search.run((t,), None, mode="focus", budget=1).states[0]
            self.assertEqual(allocation.features(state)[-1], 1)
            self.assertEqual(allocation.next_action(state).operation, "wide_exchange")
        with patch.object(knapsack, "optimum", side_effect=AssertionError):
            for mode in allocation.ALLOCATORS:
                run = search.run((t,), None, mode=mode, budget=2).checked()
                self.assertEqual(len(run.trace), 2)
                step = run.trace[-1]
                self.assertEqual(step["operation"], "wide_exchange")
                self.assertLessEqual(step["subset_states"], 2048)
                self.assertEqual(step["verdict"], "accepted")
                self.assertIn("wide_exchange", export.render(run))

    def test_skip_repeat_is_local_to_the_same_window(self):
        # Use a window that has no intervening equal-count repair.
        t = priced(12, "knapsack-3")
        run = search.run((t,), None, mode="learned", budget=4).checked()
        self.assertTrue(run.trace[2]["same_window"])
        self.assertEqual(run.trace[2]["verdict"], "accepted")
        self.assertEqual(run.trace[3]["operation"], "pair_in")
        self.assertIsNone(run.trace[2]["packing_optimum"])

    def test_certificates_must_be_feasible_consistent_and_on_time(self):
        t = priced(0, "knapsack-1")

        def first():
            return search.run((t,), None, mode="focus", budget=1).states[0]

        state = first()
        e = search.Judge().trial(state, allocation.next_action(state), None, lambda: 0)
        self.assertEqual(e["packing_method"], "two_densities")
        self.assertTrue(state.exchange_complete)
        self.assertEqual(e["packing_optimum"], state.best)
        late = first()
        e = search.Judge().trial(late, allocation.next_action(late), 1, iter((0, 2)).__next__)
        self.assertEqual(e["verdict"], "late")
        self.assertFalse(late.complete)

        def corrupt(case, inc, stats):
            stats.optimum = knapsack.value(case, inc) + 1
            return inc

        bad = first()
        with patch.object(packing, "exchange", side_effect=corrupt):
            e = search.Judge().trial(bad, allocation.next_action(bad), None, lambda: 0)
        self.assertEqual(e["verdict"], "rejected")
        self.assertFalse(bad.complete)

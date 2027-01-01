"""Adversarial checks for fixed-count repairs, certificates and replay."""

from itertools import combinations_with_replacement, product
from random import Random
from unittest import TestCase
from unittest.mock import patch

from optiagent import allocation, cardinality, export, knapsack, packing, search
from optiagent.scenarios import scenario


def priced(i, name):
    return next(t for t in scenario("probe", i, "pricing") if t.name == name)


class CardinalityTests(TestCase):
    def test_exhaustive_small_offsets_and_all_counts(self):
        for values in (
            ((1, 5), (2, 6), (2, 7), (4, 9), (6, 10)),
            *((tuple((w, w + t) for w in (2, 3, 5, 8))) for t in (-1, 0, 2)),
        ):
            for items in combinations_with_replacement(values, 5):
                choices = [
                    (
                        sum(w * z for (w, v), z in zip(items, flags, strict=True)),
                        sum(v * z for (w, v), z in zip(items, flags, strict=True)),
                    )
                    for flags in product((0, 1), repeat=5)
                ]
                for room in range(max(w for w, _ in items), sum(w for w, _ in items) + 1):
                    b = knapsack.Bag(room, items)
                    best = max(v for w, v in choices if w <= room)
                    stats = packing.Effort()
                    inc = knapsack.in_order(b) if room % 2 else ()
                    plan = cardinality.exchange(b, inc, stats)
                    score = knapsack.value(b, plan)
                    self.assertTrue(knapsack.value(b, inc) <= score <= best)
                    if stats.optimum is not None:
                        self.assertEqual(stats.optimum, score)
                        self.assertEqual(score, best)

    def test_gain_for_one_count_is_not_a_proof_for_other_counts(self):
        # Four items (three light and one heavy) cannot beat two heavy items.
        b = knapsack.Bag(12, ((1, 2),) * 3 + ((6, 7),) * 2)
        stats = packing.Effort()
        plan = cardinality.exchange(b, (), stats)
        self.assertLess(knapsack.value(b, plan), knapsack.optimum(b))
        self.assertIsNone(stats.optimum)

    def test_constant_offsets_large_gcd_and_inverse_slack(self):
        r = Random("signed distance")
        for offset in (-7, 1, 8, 40):
            for _ in range(22):
                items = tuple((w, w + offset) for w in r.choices(range(8, 42), k=64))
                cap = r.randint(140, 370)
                exact = knapsack.optimum(knapsack.Bag(cap, items))
                factor = 999983
                b = knapsack.Bag(
                    cap * factor, tuple((w * factor, v * factor) for w, v in items)
                )
                self.assertTrue(cardinality.suitable(b))
                stats = packing.Effort()
                answer = cardinality.exchange(b, (), stats)
                score = knapsack.value(b, answer)
                self.assertLessEqual(score, exact * factor)
                self.assertLessEqual(stats.subsets, 4160)
                if stats.optimum is not None:
                    self.assertEqual(stats.optimum, exact * factor)

    def test_outsize_displacement_skips_before_allocating_bits(self):
        b = knapsack.Bag(
            149_000_000, tuple((50_000_000 + i, 50_000_002 + i) for i in range(30))
        )
        self.assertFalse(cardinality.suitable(b))
        stats = packing.Effort()
        with patch.object(cardinality, "_balance", side_effect=AssertionError):
            plan = cardinality.exchange(b, (), stats)
        self.assertGreater(knapsack.value(b, plan), 0)
        self.assertIsNone(stats.optimum)

    def test_truncated_row_does_not_prove_a_suboptimal_answer(self):
        b = priced(0, "knapsack-2").case
        stats = packing.Effort()
        with patch.object(cardinality, "MAX_STATES", 1):
            answer = cardinality.exchange(b, (), stats)
        self.assertEqual(stats.subsets, 2)
        self.assertLess(knapsack.value(b, answer), knapsack.optimum(b))
        self.assertIsNone(stats.optimum)

    def test_ranked_modes_pay_for_repair_and_replay_it(self):
        task = priced(0, "knapsack-2")
        best = knapsack.optimum(task.case)
        with patch.object(cardinality, "exchange", side_effect=AssertionError):
            state = search.run((task,), None, mode="focus", budget=2).states[0]
            self.assertEqual(allocation.features(state)[-1], 0)
            self.assertEqual(allocation.next_action(state).operation, "balanced_exchange")
        with patch.object(knapsack, "optimum", side_effect=AssertionError):
            for mode in allocation.ALLOCATORS:
                run = search.run((task,), None, mode=mode, budget=4).checked()
                self.assertEqual(len(run.trace), 3)
                e = run.trace[-1]
                self.assertEqual(e["packing_method"], "priced_pairs")
                self.assertEqual(e["packing_optimum"], best)
                self.assertTrue(run.states[0].exchange_complete)
                self.assertIn("balanced_exchange", export.render(run))

    def test_successful_balanced_exchange_reopens_the_window_once(self):
        t = priced(5, "knapsack-3")
        run = search.run((t,), None, mode="learned", budget=11).checked()
        ops = [r["operation"] for r in run.trace]
        self.assertEqual(ops[1:4], ["wide_exchange", "balanced_exchange", "wide_exchange"])
        self.assertEqual(ops.count("balanced_exchange"), 1)
        self.assertIsNone(run.trace[2]["packing_optimum"])
        self.assertGreater(run.trace[2]["best"], run.trace[1]["best"])

    def test_late_and_invalid_proofs_are_discarded(self):
        task = priced(0, "knapsack-2")

        def start():
            return search.run((task,), None, mode="focus", budget=2).states[0]

        late = start()
        before = late.best
        e = search.Judge().trial(late, allocation.next_action(late), 1, iter((0, 2)).__next__)
        self.assertEqual(e["verdict"], "late")
        self.assertEqual(late.best, before)
        self.assertFalse(late.complete)

        def broken(case, inc, stats):
            stats.optimum = knapsack.value(case, inc) + 1
            return inc

        state = start()
        with patch.object(cardinality, "exchange", side_effect=broken):
            e = search.Judge().trial(state, allocation.next_action(state), None, lambda: 0)
        self.assertEqual(e["verdict"], "rejected")
        self.assertEqual(state.best, before)
        self.assertFalse(state.complete)

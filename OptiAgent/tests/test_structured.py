"""Bounded specialist actions, certificates and paid trial accounting."""

from itertools import combinations_with_replacement, product
from random import Random
from unittest import TestCase
from unittest.mock import patch

from optiagent import allocation, export, knapsack, portfolio, scheduling, search
from optiagent import structured as repair
from optiagent.scenarios import scenario


def example(index, name):
    return next(t for t in scenario("probe", index, "structured") if t.name == name)


def solve(t, cap=2, mode="focus"):
    return search.run((t,), None, mode=mode, budget=cap).checked()


class StructuredTests(TestCase):
    def test_cardinality_bound_exhaustive_small_multisets(self):
        for items in combinations_with_replacement(product((1, 2, 5), (1, 4, 7)), 4):
            choices = [
                (
                    sum(w * k for (w, v), k in zip(items, p, strict=True)),
                    sum(v * k for (w, v), k in zip(items, p, strict=True)),
                )
                for p in product((0, 1), repeat=4)
            ]
            for cap in range(max(w for w, v in items), sum(w for w, v in items) + 2):
                bag = knapsack.Bag(cap, items)
                stats = repair.Effort()
                inc = (1,)
                result = repair.item_count(bag, inc, stats)
                v = knapsack.value(bag, result)
                exact = max(v for w, v in choices if w <= cap)
                self.assertLessEqual(knapsack.value(bag, inc), v)
                self.assertLessEqual(v, exact)
                self.assertLessEqual(exact, stats.upper)
                self.assertLessEqual(stats.upper, bag.upper_bound)
                self.assertLessEqual(stats.probes, 16)

    def test_random_prices_respect_independent_dynamic_program(self):
        r = Random(208)
        for n in range(10, 85):
            items = tuple((r.randint(5, 30), r.randint(1, 100)) for _ in range(n))
            bag = knapsack.Bag(r.randint(35, 240), items)
            inc = portfolio.construct(bag, "density")
            stats = repair.Effort()
            choice = repair.item_count(bag, inc, stats)
            best = knapsack.value(bag, choice)
            truth = knapsack.optimum(bag)
            self.assertLessEqual(knapsack.value(bag, inc), best)
            self.assertLessEqual(best, truth)
            self.assertLessEqual(truth, stats.upper)

    def test_price_work_is_separate_paid_and_replayable(self):
        task = example(1, "knapsack-2")
        with patch.object(repair, "item_count", side_effect=AssertionError):
            first = solve(task, 1)
        for mode in allocation.ALLOCATORS:
            run = solve(task, 12, mode)
            self.assertEqual(len(run.trace), 2)
            before, after = run.trace
            self.assertEqual(before["best"], first.states[0].best)
            self.assertEqual(after["operation"], "item_count")
            self.assertGreater(after["best"], before["best"])
            self.assertEqual(after["best"], after["price_bound"])
            self.assertTrue(0 <= after["price_probes"] <= 16)
            self.assertTrue(run.record()["results"][0]["count_complete"])
            self.assertIn("item_count", export.render(run))

    def test_no_false_termination_from_a_loose_bound(self):
        t = example(0, "knapsack-1")
        run = solve(t, 9)
        self.assertGreater(run.trace[1]["price_bound"], run.trace[1]["best"])
        self.assertGreater(len(run.trace), 2)
        self.assertFalse(run.states[0].count_complete)
        self.assertEqual(sum(e["operation"] == "item_count" for e in run.trace), 1)

    def test_rejected_certificate_cannot_stop_search(self):
        t = example(1, "knapsack-2")

        def bad(case, inc, stats):
            stats.upper = 1
            return inc

        with patch.object(repair, "item_count", side_effect=bad):
            run = solve(t, 3)
        self.assertEqual(run.trace[1]["verdict"], "rejected")
        self.assertEqual(run.trace[0]["best"], run.trace[1]["best"])
        self.assertEqual(len(run.trace), 3)
        self.assertFalse(run.states[0].count_complete)

    def test_late_certificate_is_ignored(self):
        s = solve(example(1, "knapsack-2"), 1).states[0]
        old = s.best, s.program, s.solution
        result = search.Judge().trial(s, allocation.next_action(s), 1, iter([0, 2]).__next__)
        self.assertEqual(result["verdict"], "late")
        self.assertEqual(result["price_bound"], result["objective"])
        self.assertFalse(s.complete)
        self.assertEqual(old, (s.best, s.program, s.solution))

    def test_cover_handles_repeated_indices_and_duplicate_durations(self):
        for width in (3, 4):
            case = scheduling.Instance(12 // width, (11,) * 12)
            stats = repair.Effort()
            choice = repair.equal_load(case, (0,) * len(case.jobs), stats)
            self.assertEqual(scheduling.makespan(case, choice), case.lower_bound)
            self.assertTrue(0 < stats.nodes <= 60)
            self.assertTrue(all(choice.count(k) == width for k in range(case.machines)))

    def test_repeated_values_cannot_overrun_pair_budget(self):
        case = scheduling.Instance(5, (11,) * 20)
        inc = (0,) * 20
        stats = repair.Effort()
        self.assertEqual(repair.equal_load(case, inc, stats), inc)
        self.assertEqual(stats.nodes, 0)

    def test_cover_is_paid_and_hits_the_mathematical_bound(self):
        for name in ("schedule-1", "schedule-3"):
            t = example(1, name)
            with patch.object(repair, "equal_load", side_effect=AssertionError):
                first = solve(t, 1)
            run = solve(t, 7)
            self.assertEqual(len(run.trace), 2)
            self.assertGreater(first.states[0].best, run.states[0].best)
            self.assertTrue(0 < run.trace[1]["cover_nodes"] <= 60)
            self.assertEqual(run.trace[1]["operation"], "equal_load")
            self.assertTrue(run.record()["results"][0]["reached_bound"])
            self.assertIn("equal_load", export.render(run))

    def test_near_miss_keeps_the_old_solution_and_remaining_actions(self):
        t = example(1, "schedule-2")
        run = solve(t, 3)
        self.assertEqual(run.trace[1]["operation"], "equal_load")
        self.assertEqual(run.trace[1]["verdict"], "unchanged")
        self.assertEqual(run.trace[1]["best"], run.trace[0]["best"])
        self.assertEqual(run.trace[2]["operation"], "rebalance")
        self.assertFalse(run.states[0].complete)

    def test_inapplicable_and_extreme_inputs(self):
        case = scheduling.Instance(4, (1,) * 11 + (2,))
        self.assertIsNone(repair.suitable(case))
        self.assertEqual(repair.equal_load(case, (1,) * 12), (1,) * 12)
        with self.assertRaises(ValueError):
            repair.equal_load(case, (0,))
        items = tuple((10**15 + i, 10**18 + 7 * i) for i in range(24))
        cap = 5 * 10**15 + 12
        bag = knapsack.Bag(cap, items)
        stats = repair.Effort()
        choice = repair.item_count(bag, (), stats)
        self.assertLessEqual(knapsack.value(bag, choice), 5 * 10**18 + 7 * 12)
        self.assertGreaterEqual(stats.upper, 5 * 10**18 + 7 * 12)
        with self.assertRaises(ValueError):
            repair.item_count(bag, (1, 1))


class SpecializationTests(TestCase):
    def test_legacy_features_and_new_tree_width_are_both_checked(self):
        prior = allocation.base_allocator()
        self.assertEqual(prior["fields"], list(allocation.FIELDS))
        old = {
            **prior,
            "fields": list(allocation.SCHEDULE_FIELDS),
            "trees": {**prior["trees"], "knapsack": prior["trees"]["knapsack"][2]},
        }
        self.assertEqual(allocation.validate(old), old)
        with self.assertRaises(ValueError):
            allocation.validate(
                {**old, "trees": {**old["trees"], "tour": [len(old["fields"]), 1, 0, 0]}}
            )
        for output in ((0, 1, 0, 0, 0, 5, 1, 0, 0), (0.02, 1, 0, 0, 0, 28, 0, 1, 2)):
            for kind in old["trees"]:
                self.assertEqual(
                    allocation.priority("learned", kind, output + (0, 0), old),
                    allocation.priority("learned", kind, output + (0, 0, 1), old),
                )

    def test_eligibility_feature_precedes_one_real_action(self):
        for task in (example(1, "schedule-2"), example(0, "knapsack-1")):
            state = solve(task, 1).states[0]
            self.assertEqual(allocation.features(state)[-3:], (1, 0, 0))
            self.assertEqual(allocation.next_action(state).operation, state.specialist)
            state = solve(task, 2).states[0]
            self.assertEqual(allocation.features(state)[-3:-1], (0, 0))
            self.assertNotEqual(allocation.next_action(state).operation, state.specialist)

    def test_anchor_is_unchanged_outside_first_specialist_opportunity(self):
        from optiagent import learning

        base = allocation.base_allocator()
        before = allocation.digest(base)
        data = []
        for i in range(40):
            rows = []
            for k in base["trees"]:
                rows.append(
                    learning.Stream(
                        k,
                        allocation.digest((k, i)),
                        (
                            (
                                0.1,
                                1,
                                0.0,
                                0.0,
                                0.0,
                                30,
                                1.0,
                                0.0,
                                0.0,
                                0,
                                0,
                                int(k == "knapsack"),
                            ),
                            (0.1, 2, 1, 0.0, 0.0, 30, 1.0, 0.0, 0.0, 0, 0, 0),
                        ),
                        (0.06, 0.11),
                        3,
                    )
                )
            data.append(rows)
        policy = learning.fit(data, base=base)
        self.assertEqual(allocation.digest(base), before)
        self.assertTrue(set(base["training_ids"]) < set(policy["training_ids"]))
        self.assertEqual(policy["trees"]["tour"], base["trees"]["tour"])
        self.assertEqual(policy["trees"]["schedule"], base["trees"]["schedule"])
        for kind in ("knapsack",):
            self.assertEqual(policy["trees"][kind][2], base["trees"][kind][2])
            self.assertAlmostEqual(policy["trees"][kind][3], 0.06)
            for flag in (0, 1):
                x = (0.11, 1, 0, 0.0, 0.0, 30, 1.0, 0.0, 0.0, 0, 0, flag)
                f = allocation.priority("learned", kind, x, policy)
                g = allocation.priority("learned", kind, x, base)
                self.assertEqual(f == g, not flag)
        sparse = learning.fit(data[:31], base=base)
        self.assertEqual(sparse["trees"], base["trees"])
        duplicate = learning.Stream("schedule", base["training_ids"][0], (), (), 1)
        with self.assertRaises(ValueError):
            learning.fit([[duplicate]], base=base)

    def test_disjoint_actions_leave_original_solver_priorities_unchanged(self):
        tasks = tuple(
            t for t in scenario("probe", 8, "structured") if t.name.startswith("tour")
        )
        # The legacy prior can vary only on eligible knapsacks.
        old = allocation.base_allocator()
        legacy = {
            **old,
            "fields": list(allocation.SCHEDULE_FIELDS),
            "trees": {**old["trees"], "knapsack": old["trees"]["knapsack"][2]},
        }
        default = search.run(tasks, None, mode="learned", allocator=legacy, budget=10)
        base = search.run(
            tasks, None, mode="learned", allocator=allocation.base_allocator(), budget=10
        )
        self.assertEqual([s.program for s in default.states], [s.program for s in base.states])
        self.assertEqual([r["best"] for r in default.trace], [r["best"] for r in base.trace])

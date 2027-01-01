"""A local repair may change three machines while keeping the global budget."""

from itertools import combinations, product
from random import Random
from unittest import TestCase

from optiagent import allocation, export, portfolio, repack, scheduling, search, structured
from optiagent.scenarios import scenario


def jobs(i):
    return next(t for t in scenario("probe", i, "short_runs") if t.name == "schedule-1")


class RepackTests(TestCase):
    def test_a_gap_that_no_pair_can_close(self):
        c = scheduling.Instance(3, (6, 4, 1, 3, 5, 8))
        inc = (0, 0, 1, 1, 1, 2)
        load = portfolio._loads(c, inc)
        self.assertEqual(load, [10, 9, 8])
        for pair in combinations(range(3), 2):
            p = tuple(w for w, k in zip(c.jobs, inc, strict=True) if k in pair)
            part = scheduling.Instance(2, p)
            value = min(scheduling.makespan(part, a) for a in product((0, 1), repeat=len(p)))
            self.assertEqual(value, max(load[i] for i in pair))
        stats = structured.Effort()
        new = repack.improve(c, inc, stats)
        self.assertEqual(portfolio._loads(c, new), [9, 9, 9])
        self.assertEqual(stats.changes, 1)
        self.assertEqual(new, portfolio.improve(c, inc, "three_machines", 1))

    def test_sorted_load_pruning_agrees_with_exact_reference(self):
        rng = Random(12345)
        for n in range(1, 11):
            for high in (1, 4, 39, 10**9):
                for _ in range(9):
                    p = tuple(rng.randint(1, high) for _ in range(n))
                    c = scheduling.Instance(3, p)
                    target = scheduling.optimum(c)
                    ids = list(range(n))
                    rng.shuffle(ids)
                    self.assertIsNone(repack._rebuild(p, ids, target, [100_000]))
                    candidate = repack._rebuild(p, ids, sum(p) + 1, [100_000])
                    self.assertEqual(sorted(j for b in candidate for j in b), list(range(n)))
                    self.assertEqual(max(sum(p[j] for j in b) for b in candidate), target)
        self.assertIsNone(repack._rebuild((1,) * 21, range(21), 25, [1]))
        self.assertIsNone(repack._rebuild((1,) * 6, range(6), 9, [0]))

    def test_bounded_effort_across_sizes_and_identical_weights(self):
        rng = Random(43516)
        moved = False
        for n in (8, 16, 27, 49, 108, 128):
            for m in (1, 2, 3, 6, 12, 31, 60):
                for span in (1, 2, 512, 10**9):
                    c = scheduling.Instance(m, tuple(rng.randint(1, span) for _ in range(n)))
                    inc = tuple(rng.randrange(m) for _ in range(n))
                    stats = structured.Effort()
                    new = repack.improve(c, inc, stats)
                    if new != inc:
                        moved = True
                        self.assertLess(
                            scheduling.makespan(c, new), scheduling.makespan(c, inc)
                        )
                    self.assertLessEqual(stats.changes, min(stats.windows, 9))
                    self.assertLessEqual(stats.windows, 14)
                    self.assertLessEqual(stats.nodes, min(950, stats.windows * 120))
                    self.assertEqual(new, repack.improve(c, inc))
        self.assertTrue(moved)
        with self.assertRaises(ValueError):
            repack.improve(c, (0,))

    def test_visible_attempts_and_replay(self):
        for mode in allocation.ALLOCATORS:
            result = search.run((jobs(5),), None, mode=mode, budget=4).checked()
            start, again, regular, repair = result.trace
            self.assertEqual(start["operation"], "partition_fit")
            self.assertTrue(start["pair_cap_reached"])
            self.assertEqual(again["operation"], "group_swap")
            self.assertEqual(regular["operation"], "rebalance")
            self.assertEqual(repair["operation"], "three_machines")
            self.assertGreater(repair["before"], repair["best"])
            self.assertTrue(0 < repair["repacks"] <= 9)
            self.assertTrue(0 < repair["reassign_nodes"] <= 950)
            self.assertIn("three_machines", export.render(result))
            self.assertEqual(len(result.states[0].history), 4)

    def test_failed_repair_and_deadline_preserve_recipe(self):
        t = jobs(1)
        run = search.run((t,), None, mode="focus", budget=4).checked()
        self.assertFalse(run.trace[0]["pair_cap_reached"])
        self.assertEqual(run.trace[1]["operation"], "three_machines")
        self.assertEqual(run.trace[1]["verdict"], "unchanged")
        self.assertEqual(run.trace[3]["operation"], "swap")
        other = search.run((jobs(5),), None, mode="recent", budget=3)
        s = other.states[0]
        old = s.solution, s.program, s.best
        event = search.Judge().trial(s, allocation.next_action(s), 2, iter((0, 3)).__next__)
        self.assertEqual(event["verdict"], "late")
        self.assertEqual((s.solution, s.program, s.best), old)
        self.assertNotIn("repacks", event)
        other.checked()

    def test_constructor_only_selects_a_refinement_if_it_improves(self):
        rng = Random(421)
        split = False
        compared = False
        for n, m in ((15, 5), (16, 3), (24, 11), (38, 12), (68, 24), (101, 12)):
            for _ in range(38):
                c = scheduling.Instance(m, tuple(rng.randint(12, 32) for _ in range(n)))
                inc = portfolio.construct(c, "bounded_fit")
                stats = structured.Effort()
                new = portfolio.construct(c, "partition_fit", effort=stats)
                self.assertLessEqual(scheduling.makespan(c, new), scheduling.makespan(c, inc))
                if not repack.suitable(c):
                    self.assertEqual(new, inc)
                split |= stats.split
                passes = 1 + int(stats.compared)
                compared |= stats.compared
                self.assertLessEqual(stats.pairs, 384 * passes)
                self.assertLessEqual(stats.swaps, 32 * passes)
        self.assertTrue(split and compared)

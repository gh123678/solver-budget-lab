"""A pair exchange is a single bounded and replayable repair."""

from copy import deepcopy
from itertools import combinations_with_replacement
from random import Random
from unittest import TestCase
from unittest.mock import patch

from optiagent import (
    allocation,
    export,
    learning,
    portfolio,
    repack,
    scheduling,
    search,
    structured,
)
from optiagent.scenarios import scenario


def jobs(index=5):
    return next(t for t in scenario("probe", index, "short_runs") if t.name == "schedule-1")


class GroupExchangeTests(TestCase):
    def test_integer_choice_matches_exhaustive_including_half_units(self):
        for active in combinations_with_replacement(range(7), 4):
            for removed in range(10):
                for delta in range(1, 15):

                    def gain(weight, removed=removed, delta=delta):
                        change = removed - weight
                        return min(change, delta - change)

                    i = structured._nearest(active, removed, delta)
                    self.assertTrue(0 <= i < len(active))
                    self.assertEqual(gain(active[i]), max(gain(w) for w in active))

    def test_duplicate_jobs_are_distinct_and_large_groups_are_capped(self):
        p = (4,) * 10
        options, weights = structured._options(p, [1, 4, 5])
        self.assertEqual(weights, [0, 4, 4, 4, 8, 8, 8])
        self.assertEqual(len(set(options)), len(options))
        self.assertEqual(len(structured._options(p, list(range(8)))[0]), 37)
        self.assertEqual(len(structured._options(p, list(range(9)))[0]), 10)

    @patch.object(repack, "suitable", lambda case: False)
    def test_group_swap_remains_a_paid_repair_without_partition_fit(self):
        task = jobs()
        with patch.object(structured, "group_swap", side_effect=AssertionError):
            first = search.run((task,), None, mode="focus", budget=1).checked()
            state = first.states[0]
            self.assertEqual(allocation.features(state)[-3:], (0, 1, 0))
            self.assertEqual(allocation.next_action(state).operation, "group_swap")
        for mode in allocation.ALLOCATORS:
            run = search.run((task,), None, mode=mode, budget=8).checked()
            exchange = run.trace[1]
            self.assertEqual(exchange["operation"], "group_swap")
            self.assertEqual(sum(e["operation"] == "group_swap" for e in run.trace), 1)
            self.assertGreater(exchange["before"], exchange["best"])
            self.assertTrue(0 < exchange["pair_checks"] <= 32 * 12)
            self.assertTrue(0 < exchange["bundle_swaps"] <= 32)
            self.assertIn("group_swap", export.render(run))
            self.assertEqual(allocation.features(run.states[0])[-3:], (0, 0, 0))
            self.assertFalse(run.states[0].complete)

    def test_proven_schedule_does_not_spend_a_second_attempt(self):
        task = jobs(0)
        run = search.run((task,), None, mode="learned", budget=3).checked()
        self.assertEqual(len(run.trace), 1)
        self.assertGreater(task.case.count_bound, task.case.lower_bound)
        self.assertEqual(run.states[0].best, task.case.count_bound)
        self.assertTrue(run.record()["results"][0]["reached_bound"])

    @patch.object(repack, "suitable", lambda case: False)
    def test_stall_leaves_the_plan_intact(self):
        task = jobs(1)
        run = search.run((task,), None, mode="focus", budget=3).checked()
        self.assertEqual(run.trace[1]["operation"], "group_swap")
        self.assertEqual(run.trace[1]["verdict"], "unchanged")
        self.assertEqual(run.trace[2]["operation"], "rebalance")
        self.assertEqual(run.trace[0]["best"], run.trace[1]["best"])

    @patch.object(repack, "suitable", lambda case: False)
    def test_late_descent_does_not_overwrite_the_incumbent(self):
        t = jobs()
        state = search.run((t,), None, mode="recent", budget=1).states[0]
        old = state.program, state.solution, state.best
        event = search.Judge().trial(
            state, allocation.next_action(state), 2, iter([0, 3]).__next__
        )
        self.assertEqual(event["verdict"], "late")
        self.assertGreater(event["bundle_swaps"], 0)
        self.assertEqual(old, (state.program, state.solution, state.best))

    def test_never_worsens_or_loses_jobs_on_wide_inputs(self):
        rng = Random(1729)
        for n in (1, 8, 17, 64, 93, 128):
            for m in (1, 2, 4, 13, 59):
                for span in (1, 14, 10**9):
                    p = tuple(rng.randint(1, span) for i in range(n))
                    c = scheduling.Instance(m, p)
                    inc = tuple(rng.randrange(m) for i in range(n))
                    effort = structured.Effort()
                    answer = structured.group_swap(c, inc, effort)
                    peak = scheduling.makespan(c, answer)
                    self.assertLessEqual(peak, scheduling.makespan(c, inc))
                    self.assertLessEqual(effort.swaps, 32)
                    self.assertLessEqual(effort.pairs, 384)
                    self.assertEqual(answer, portfolio.improve(c, inc, "group_swap", 2))
        with self.assertRaises(ValueError):
            structured.group_swap(c, (1,))

    def test_new_action_cannot_override_a_previous_specialist(self):
        c = scheduling.Instance(6, (10, 11, 12) * 6)
        self.assertEqual(structured.suitable(c), "equal_load")
        other = scheduling.Instance(4, (1,) * 21)
        self.assertIsNone(structured.suitable(other))

    def test_case_only_selection_and_no_general_priority_drift(self):
        policy = allocation.base_allocator()
        base = {
            **policy,
            "fields": list(allocation.SCHEDULE_FIELDS),
            "trees": {**policy["trees"], "knapsack": policy["trees"]["knapsack"][2]},
        }
        allocation.validate(base)
        for group in ("balanced", "noisy", "structured", "short_runs"):
            for task in scenario("probe", 5, group):
                stream = learning.observe(task)
                for idx, x in enumerate(stream.observations):
                    self.assertLessEqual(sum(x[9:12]), 1)
                    if x[10]:
                        self.assertEqual(stream.kind, "schedule")
                        self.assertEqual(idx, 0)
                    if not x[11]:
                        self.assertEqual(
                            allocation.priority("learned", stream.kind, x, base),
                            allocation.priority("learned", stream.kind, x, policy),
                        )
        legacy = deepcopy(base)
        legacy["fields"] = list(allocation.CLASSIC_FIELDS)
        legacy["trees"] = {k: 0.25 for k in legacy["trees"]}
        self.assertEqual(allocation.validate(legacy), legacy)

"""Continuation is local to one unchanged route and is recorded in the recipe."""

from itertools import count
from unittest import TestCase
from unittest.mock import patch

from optiagent import allocation, domain, export, search, tour
from optiagent.agents import Program, State
from optiagent.scenarios import scenario


def example():
    return scenario("probe", 141, "balanced")[3]


def trace(task, n, feedback=True):
    state = State(task, None, use_counts=True)
    judge = search.Judge(feedback=feedback)
    for _ in range(n):
        action = allocation.next_action(state)
        judge.trial(state, action, None, lambda: 0)
    return state


class ContinuationTests(TestCase):
    def test_two_unsuccessful_groups_continue_with_the_third(self):
        task = example()
        state = trace(task, 1)
        self.assertEqual(state.history[0]["checked_groups"], 2)
        self.assertEqual(state.best, 16658)
        # Restarting on the same two groups cannot find anything here.
        self.assertIs(tour.improve(task.case, state.solution, "cross_links", 1), state.solution)
        step = allocation.next_action(state)
        self.assertEqual((step.operation, step.step), ("resume_links", 3))
        with patch.object(tour, "_three_link_repair", wraps=tour._three_link_repair) as scan:
            event = search.Judge(feedback=True).trial(state, step, None, lambda: 0)
        self.assertEqual(event["verdict"], "accepted")
        self.assertEqual(scan.call_count, 2)
        first = scan.call_args_list[0]
        self.assertEqual(first.args[2], 3)
        self.assertTrue(first.kwargs["skip_first"])
        self.assertEqual(first.kwargs["width"], 8)
        self.assertEqual(state.best, 16617)
        self.assertEqual(state.solution, state.program.replay(task.case))

    def test_change_after_last_scan_invalidates_prefix(self):
        state = trace(scenario("probe", 1, "shifted")[5], 1)
        row = state.history[-1]
        self.assertTrue(row["polished"])
        self.assertGreater(row["link_misses"], 0)
        self.assertNotIn("checked_groups", row)
        self.assertEqual(allocation.next_action(state).operation, "cross_links")

    def test_after_a_new_middle_route_only_its_last_group_can_count(self):
        task = scenario("probe", 0, "shifted")[1]
        state = trace(task, 4)
        self.assertEqual(state.history[-1]["checked_groups"], 1)
        p = allocation.next_action(state)
        self.assertEqual((p.operation, p.step), ("resume_links", 2))
        event = search.Judge(feedback=True).trial(state, p, None, lambda: 0)
        self.assertEqual(event["verdict"], "accepted")
        self.assertTrue(event["polished"])
        self.assertNotIn("checked_groups", event)
        self.assertEqual(allocation.next_action(state).operation, "cross_links")

    def test_unchanged_continuation_does_not_repeat_cross_links(self):
        state = trace(scenario("probe", 0, "shifted")[0], 2)
        last = state.history[-1]
        self.assertEqual((last["operation"], last["verdict"]), ("resume_links", "unchanged"))
        self.assertNotIn("checked_groups", last)
        self.assertEqual(allocation.next_action(state).operation, "two_opt")
        self.assertEqual(state.program.edits, ())

    def test_tie_and_feedback_switch_do_not_change_a_single_stream(self):
        for mode in allocation.ALLOCATORS:
            run = search.run((example(),), None, mode=mode, budget=2).checked()
            self.assertEqual(run.states[0].best, 16617)
            self.assertEqual(run.trace[-1]["operation"], "resume_links")
            self.assertEqual(run.trace[-1]["step"], 3)
            self.assertIn("resume_links", export.render(run))
        state = trace(example(), 1, False)
        self.assertEqual(state.history[-1]["checked_groups"], 2)
        self.assertNotIn("link_moves", state.history[-1])

    def test_late_and_invalid_attempts_do_not_pass_on_search_state(self):
        keys = {"checked_groups", "link_misses", "polished", "bridge_stalled", "bridge_moves"}
        for mode in ("late", "rejected"):
            for depth in (0, 1):
                state = trace(example(), depth)
                action = allocation.next_action(state)
                before = state.solution, state.best, state.program
                name = "improve" if action.edit else "construct"
                effect = ValueError if mode == "rejected" else getattr(tour, name)
                with patch.object(tour, name, side_effect=effect):
                    event = search.Judge(feedback=True).trial(
                        state, action, 5, iter((2, 8 if mode == "late" else 4)).__next__
                    )
                self.assertEqual(event["verdict"], mode)
                self.assertEqual((state.solution, state.best, state.program), before)
                self.assertTrue(keys.isdisjoint(event))
                self.assertTrue(keys.isdisjoint(state.history[-1]))
                if state.best is not None:
                    self.assertEqual(
                        allocation._trace_features(state), (0,) * len(allocation.ROUTE_FIELDS)
                    )

    def test_recipes_transfer_without_any_cached_information(self):
        recipe = Program("cross_path", (("resume_links", 3),))
        for task in (*domain.batch("dev", 681), *scenario("probe", 148, "shifted")):
            if domain.family(task.case) != "tour":
                continue
            start = tour.construct(task.case, "cross_path")
            self.assertLessEqual(
                tour.length(task.case, recipe.replay(task.case)), tour.length(task.case, start)
            )
        task = example()
        start = tour.construct(task.case, "cross_path")
        for step in (False, 1.0, 0, 1, 8, 10**6):
            with self.assertRaises(ValueError):
                tour.improve(task.case, start, "resume_links", step)

    def test_timed_search_uses_only_available_information(self):
        result = search.run(
            (example(),),
            None,
            mode="learned",
            budget=2,
            time_ms=80,
            clock=count(0, 1000).__next__,
        ).checked()
        self.assertEqual(result.states[0].best, 16617)
        self.assertEqual(result.trace[1]["step"], 3)
        self.assertNotIn("timing", result.trace[0])

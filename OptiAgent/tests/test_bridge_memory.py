"""Failed bridge searches are local to an immutable input and one incumbent."""

from copy import copy, deepcopy
from unittest import TestCase
from unittest.mock import patch

from optiagent import allocation, bridges, domain, search, tour
from optiagent.agents import State
from optiagent.scenarios import scenario


def initial(index=0, group="shifted", task=0):
    item = scenario("probe", index, group)[task]
    state = State(item, None, use_counts=True)
    judge = search.Judge(feedback=True)
    judge.trial(state, allocation.next_action(state), None, lambda: 0)
    return state, judge


class BridgeMemoryTests(TestCase):
    def test_unchanged_prefix_needs_no_second_bridge_or_table(self):
        state, judge = initial()
        other = deepcopy(state)
        other.checked_bridge = None
        op = allocation.next_action(state)
        self.assertEqual(op.operation, "resume_links")
        self.assertIs(state.checked_bridge.route, state.solution)
        self.assertIsNotNone(state.checked_bridge.table)
        expected = judge.trial(other, op, None, lambda: 0)
        with (
            patch.object(bridges, "exchange", side_effect=AssertionError),
            patch.object(tour, "_cut_table", side_effect=AssertionError),
        ):
            actual = judge.trial(state, op, None, lambda: 0)
        self.assertEqual(actual["verdict"], "unchanged")
        self.assertEqual(actual, expected)
        self.assertEqual(state.program, other.program)
        self.assertEqual(len(state.history), 2)

    def test_reusing_a_bridge_does_not_skip_the_second_pivot_search(self):
        state, judge = initial(3, "varied", 6)
        self.assertIsNone(state.checked_bridge.table)
        with (
            patch.object(bridges, "exchange", side_effect=AssertionError),
            patch.object(tour, "_three_link_repair", wraps=tour._three_link_repair) as work,
        ):
            row = judge.trial(state, allocation.next_action(state), None, lambda: 0)
        self.assertEqual(row["verdict"], "accepted")
        self.assertEqual(work.call_count, 2)
        self.assertIsNone(state.checked_bridge)
        with patch.object(bridges, "exchange", wraps=bridges.exchange) as check:
            self.assertEqual(state.program.replay(state.case), state.solution)
            self.assertGreaterEqual(check.call_count, 2)

    def test_change_at_the_first_pivot_requires_a_fresh_bridge(self):
        state, judge = initial(task=7)
        self.assertIsNotNone(state.checked_bridge)
        with patch.object(bridges, "exchange", wraps=bridges.exchange) as check:
            row = judge.trial(state, allocation.next_action(state), None, lambda: 0)
        self.assertEqual(row["verdict"], "accepted")
        self.assertEqual(check.call_count, 1)
        self.assertIsNone(state.checked_bridge)
        self.assertEqual(state.solution, state.program.replay(state.case))

    def test_equal_but_new_route_or_case_cannot_claim_an_old_scan(self):
        for replace_case in (False, True):
            state, judge = initial()
            if replace_case:
                state.task = domain.Task(state.task.name, copy(state.case))
                self.assertIsNot(state.case, state.checked_bridge.case)
            else:
                state.solution = tuple(list(state.solution))
                self.assertIsNot(state.solution, state.checked_bridge.route)
            with (
                patch.object(bridges, "exchange", wraps=bridges.exchange) as check,
                patch.object(tour, "_cut_table", wraps=tour._cut_table) as construct,
            ):
                judge.trial(state, allocation.next_action(state), None, lambda: 0)
            self.assertEqual(check.call_count, 1)
            self.assertEqual(construct.call_count, 1)

    def test_timeout_cannot_install_or_replace_a_check(self):
        prior, judge = initial()
        late = State(prior.task, None, use_counts=True)
        for state in (late, prior):
            before = state.checked_bridge
            row = judge.trial(state, allocation.next_action(state), 5, iter((1, 6)).__next__)
            self.assertEqual(row["verdict"], "late")
            self.assertIs(state.checked_bridge, before)
        self.assertIsNone(late.checked_bridge)
        self.assertIsNotNone(prior.checked_bridge)

    def test_mutating_the_ranking_feedback_does_not_create_a_check(self):
        state, judge = initial()
        state.checked_bridge = None
        state.history[-1]["bridge_stalled"] = True
        with patch.object(bridges, "exchange", wraps=bridges.exchange) as inspect:
            judge.trial(state, allocation.next_action(state), None, lambda: 0)
        self.assertEqual(inspect.call_count, 1)

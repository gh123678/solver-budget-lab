"""Cross-check bounded moves, queue order, and the forecast-driven scheduler."""

from itertools import combinations
from random import Random
from unittest import TestCase
from unittest.mock import patch

from optiagent import domain, knapsack, model, portfolio, search
from optiagent.agents import Council, Forecast, State
from optiagent.knapsack import Bag
from optiagent.scheduling import Instance


class ExchangeTests(TestCase):
    def test_cutoff_and_split_enumeration_against_all_small_subsets(self):
        rng = Random(4721)
        with patch.object(knapsack, "optimum", side_effect=AssertionError):
            for n in range(1, 13):
                for variant in range(7):
                    cap = rng.randint(11, 60)
                    items = tuple(
                        (w, w if variant == 0 else rng.randint(1, 85))
                        for w in rng.choices(range(1, cap + 1), k=n)
                    )
                    case = Bag(cap, items)
                    target = max(
                        sum(v for w, v in subset)
                        for count in range(n + 1)
                        for subset in combinations(items, count)
                        if sum(w for w, v in subset) <= cap
                    )
                    for answer in ((), knapsack.in_order(case), knapsack.density(case)):
                        result = portfolio.improve(case, answer, "exchange", 1)
                        self.assertEqual(knapsack.value(case, result), target)
                        if target == knapsack.value(case, answer):
                            self.assertEqual(result, answer)

    def test_large_costs_have_bounded_neighborhoods(self):
        rng = Random(241)
        for _ in range(20):
            case = Bag(
                10**9, tuple((rng.randint(1, 10**8), rng.randint(1, 10**9)) for _ in range(128))
            )
            initial = knapsack.in_order(case)
            with patch.object(knapsack, "_bundles", wraps=knapsack._bundles) as enum:
                improved = knapsack.exchange(case, initial)
            self.assertEqual(enum.call_count, 2)
            self.assertTrue(all(len(c.args[1]) <= 6 for c in enum.call_args_list))
            self.assertLessEqual(len(set(initial) ^ set(improved)), 12)
            self.assertGreaterEqual(
                knapsack.value(case, improved), knapsack.value(case, initial)
            )

    def test_only_the_original_window_can_establish_coverage(self):
        case = domain.synthetic("knapsack", "dev", 14)
        state = State(domain.Task("truncated", case), None)
        judge = search.Judge()
        for op in ("value", "exchange"):
            action = search.Proposal("test", op, op == "exchange", 0.1)
            judge.trial(state, action, None, lambda: 0)
        self.assertEqual(state.best, 152)
        self.assertTrue(knapsack.exchange_is_complete(case, state.solution, state.best))
        self.assertFalse(state.exchange_complete)
        judge.trial(state, action, None, lambda: 0)
        self.assertEqual(state.best, 154)
        self.assertTrue(state.exchange_complete)

    def test_complete_window_closes_only_after_validation_and_on_time(self):
        case = domain.synthetic("knapsack", "dev", 2)
        self.assertEqual(case.upper_bound, 87)
        judge = search.Judge()
        state = State(domain.Task("easy", case), None)
        judge.trial(state, search.Proposal("test", "density", False, 1), None, lambda: 0)
        proposal = search.Proposal("test", "exchange", True, 0.1)
        with patch.object(portfolio, "improve", return_value=(-1,)):
            result = judge.trial(state, proposal, None, lambda: 0)
            self.assertEqual(result["verdict"], "rejected")
            self.assertFalse(state.exchange_complete)
        result = judge.trial(state, proposal, 10, iter([0, 11]).__next__)
        self.assertEqual(result["verdict"], "late")
        self.assertEqual(state.best, 78)
        self.assertFalse(state.exchange_complete)
        judge.trial(state, proposal, None, lambda: 0)
        self.assertTrue(state.exchange_complete)
        self.assertEqual(state.best, 81)
        self.assertEqual(Council().proposals(state, "D"), [])

    def test_complete_windows_on_longer_lists_against_independent_weight_table(self):
        rng = Random(9137)
        complete = 0
        for _ in range(180):
            case = Bag(75, tuple((rng.randint(1, 60), rng.randint(1, 80)) for _ in range(22)))
            incumbent = knapsack.density(case)
            if not knapsack.exchange_is_complete(
                case, incumbent, knapsack.value(case, incumbent)
            ):
                continue
            complete += 1
            values = [0] * (case.capacity + 1)
            for w, v in case.items:
                for i in range(case.capacity, w - 1, -1):
                    values[i] = max(values[i], values[i - w] + v)
            answer = knapsack.exchange(case, incumbent)
            self.assertEqual(knapsack.value(case, answer), values[-1])
        self.assertGreater(complete, 50)

    def test_invalid_inputs_are_rejected_even_on_the_shortcut(self):
        case = Bag(9, ((4, 5), (7, 9)))
        for choice, step in [((0, 1), 1), ((0, 0), 1), ((-1,), 1), ((), 0), ((), True)]:
            with self.assertRaises(ValueError):
                portfolio.improve(case, choice, "exchange", step)


def scan(tasks, policy, mode, budget):
    """Small independent full-scan scheduler, using the same council and judge."""
    states = [State(task, None) for task in tasks]
    council = Council()
    trace = []

    def rank(s):
        depth = len(s.history)
        if mode in ("baseline", "static", "A"):
            return depth
        return depth > 0, -s.priority(mode in ("C", "D")), depth

    for _ in range(budget):
        for state in sorted(states, key=rank):
            if state.best == domain.bound(state.case):
                continue
            if state.estimate is None and mode not in ("baseline", "static"):
                state.estimate = model.predict(state.case, policy)
            options = council.proposals(state, mode)
            if options:
                break
        else:
            break
        action = options[0]
        result = search.Judge().trial(state, action, None, lambda: 0)
        council.specialist.observe(state, action, result["gain"])
        trace.append((state.task.name, action.operation, action.step, result["best"]))
    return trace


class QueueTests(TestCase):
    def test_queue_matches_stable_full_scan_even_when_actions_exhaust(self):
        policy = model.read_model()
        tied = tuple(domain.Task(str(i), Instance(2, (4, 4, 4))) for i in range(5))
        for tasks in (tied, domain.batch("dev", 2031), domain.batch("dev", 2050)):
            for mode in search.STRATEGIES:
                result = search.run(tasks, policy, mode=mode, budget=175).checked()
                actual = [
                    (s["task"], s["operation"], s["step"], s["best"]) for s in result.trace
                ]
                self.assertEqual(actual, scan(tasks, policy, mode, 175))

    def test_repair_forecast_matters_only_in_modes_with_repairs(self):
        # Equal gaps and switching gains. The second case has a stronger repair.
        tasks = tuple(domain.Task(str(i), Instance(2, (4 * i,) * 3)) for i in (1, 2))

        def predict(case, _):
            methods = portfolio.methods(case)
            edits = portfolio.edits(case, (0, 0, 1), 1)
            return Forecast(
                methods,
                dict.fromkeys(methods, 0.01),
                {(m, n): 0.01 for m in methods for n in methods},
                {(m, e): case.jobs[0] / 100 for m in methods for e in edits},
            )

        with patch.object(search, "predict", side_effect=predict):
            for mode in ("B", "C", "D"):
                result = search.run(tasks, None, budget=3, mode=mode)
                self.assertEqual(
                    [r["task"] for r in result.trace], ["1", "2", "1" if mode == "B" else "2"]
                )

    def test_reprioritization_work_is_bounded_by_trials(self):
        tasks = tuple(domain.Task(str(i), Instance(2, (4, 4, 4))) for i in range(128))
        policy = model.read_model()
        with patch.object(State, "priority", autospec=True, side_effect=State.priority) as fn:
            out = search.run(tasks, policy, budget=200)
        self.assertEqual(len(out.trace), 200)
        self.assertLessEqual(fn.call_count, len(out.trace))
        self.assertEqual([r["task"] for r in out.trace[:128]], [t.name for t in tasks])

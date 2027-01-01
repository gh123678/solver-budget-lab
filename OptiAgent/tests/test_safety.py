"""Exercise the search loop without network access, real sleeps or reference optima."""

from unittest import TestCase
from unittest.mock import Mock, patch

from optiagent import domain, portfolio, search
from optiagent.agents import Council, Program, Proposal, Specialist, State
from optiagent.domain import Task
from optiagent.knapsack import Bag
from optiagent.model import Forecast
from optiagent.scheduling import Instance

# LPT has makespan 17. Jobs 8+7 and 6+5+4 achieve the lower bound of 15.
JOBS = Task("schedule", Instance(2, (8, 7, 6, 5, 4)))
# Integral schedules cannot attain the fractional bound of 6.
PLATEAU = Task("plateau", Instance(2, (4, 4, 4)))
PACK = Task("bag", Bag(50, ((10, 60), (20, 100), (30, 120))))


def forecast(case, model):
    """Deterministic forecasts isolate planner effects from fitted model weights."""
    api = domain.library(case)
    methods = api.methods(case)
    edits = api.edits(case, (0,) * len(case.jobs) if isinstance(case, Instance) else (), 1)
    return Forecast(
        tuple(methods),
        dict.fromkeys(methods, 0.1),
        {(i, j): 0.01 for i in methods for j in methods if i != j},
        {(i, e): 0.03 for i in methods for e in edits},
    )


class Clock:
    now = 0

    def __call__(self):
        return self.now


class TimeTests(TestCase):
    def test_planning_can_exhaust_the_clock_before_any_candidate(self):
        clock = Clock()

        def slow_prediction(case, model):
            clock.now = 2_000_000
            return forecast(case, model)

        with (
            patch.object(search, "predict", side_effect=slow_prediction),
            patch.object(portfolio, "construct") as construct,
        ):
            run = search.run((JOBS,), None, mode="A", time_ms=1, clock=clock)
        construct.assert_not_called()
        self.assertEqual((run.stop, run.trace), ("time", []))
        self.assertIsNone(run.record()["results"][0]["objective"])

    def test_advice_arriving_after_deadline_cannot_dispatch_an_edit(self):
        clock = Clock()
        adviser = Mock(tokens=0)

        def slow_decision(context, **kwargs):
            clock.now = 1_500_000
            return 0

        adviser.choose.side_effect = slow_decision
        with (
            patch.object(search, "predict", side_effect=forecast),
            patch.object(portfolio, "construct", wraps=portfolio.construct) as construct,
            patch.object(portfolio, "improve") as improve,
        ):
            run = search.run((PLATEAU,), None, time_ms=1, clock=clock, advisor=adviser)
        self.assertEqual(run.stop, "time")
        self.assertEqual(len(run.trace), 1)
        self.assertEqual(run.advisor_stats["calls"], 1)
        construct.assert_called_once()
        improve.assert_not_called()
        run.checked()

    def test_validation_overrun_cannot_promote_a_better_result(self):
        clock = Clock()

        def validate(case, solution):
            result = domain.measure(case, solution)
            if result == 15:
                clock.now = 1_000_001
            return result

        with patch.object(search, "measure", side_effect=validate):
            run = search.run((JOBS,), None, mode="baseline", time_ms=1, clock=clock)
        self.assertEqual((run.stop, len(run.trace)), ("time", 2))
        late = run.trace[-1]
        self.assertEqual((late["verdict"], late["best"], late["gain"]), ("late", 17, 0))
        self.assertEqual(run.states[0].program, Program("longest"))
        self.assertGreater(run.elapsed_ns, 1_000_000)
        run.checked()

    def test_invalid_configuration_never_calls_the_solver(self):
        invalid = [
            {"budget": True},
            {"budget": 0},
            {"budget": 10001},
            {"budget": 1.5},
            {"time_ms": True},
            {"time_ms": float("nan")},
            {"time_ms": float("inf")},
            {"time_ms": 0},
            {"call_limit": -1},
            {"call_limit": True},
            {"mode": "unknown"},
            {"mode": "C", "advisor": Mock()},
        ]
        with patch.object(portfolio, "construct") as constructor:
            for options in invalid:
                with self.subTest(options=options), self.assertRaises(ValueError):
                    search.run((JOBS,), None, **options)
            for tasks in ((), (JOBS, JOBS)):
                with self.assertRaises(ValueError):
                    search.run(tasks, None, mode="baseline")
        constructor.assert_not_called()


class ValidationTests(TestCase):
    def setUp(self):
        self.judge = search.Judge()
        self.clock = Clock()

    def submit(self, state, operation, edit=False):
        action = Proposal("tester", operation, edit, 0.1)
        return self.judge.trial(state, action, None, self.clock)

    def test_no_repair_without_a_verified_parent(self):
        state = State(JOBS, None)
        with patch.object(portfolio, "improve") as improve:
            outcome = self.submit(state, "swap", True)
        improve.assert_not_called()
        self.assertEqual(outcome["verdict"], "rejected")
        self.assertIsNone(state.best)
        self.assertIsNone(state.program)

    def test_invalid_execution_and_bound_violation_preserve_incumbent(self):
        state = State(JOBS, None)
        self.submit(state, "longest")
        frozen = state.best, state.solution, state.program
        with patch.object(portfolio, "improve", return_value=(0, 1)):
            invalid = self.submit(state, "swap", True)
        with patch.object(portfolio, "construct", side_effect=ArithmeticError):
            crashed = self.submit(state, "slack")
        with patch.object(search, "measure", return_value=14):
            impossible = self.submit(state, "best_fit")
        for outcome in (invalid, crashed, impossible):
            self.assertEqual((outcome["verdict"], outcome["gain"]), ("rejected", 0))
        self.assertEqual(frozen, (state.best, state.solution, state.program))
        self.assertEqual(state.stale, 3)
        self.assertEqual(state.attempted_edits, {"swap"})
        self.assertEqual(self.submit(state, "two_for_one", True)["verdict"], "accepted")
        self.assertEqual((state.stale, state.best, state.attempted_edits), (0, 15, set()))
        self.assertEqual(state.program.replay(state.case), state.solution)

    def test_maximization_checks_weight_duplicates_and_strict_improvement(self):
        state = State(PACK, None)
        self.assertEqual(self.submit(state, "density")["best"], 160)
        for choice in ((2, 1, 0), (2, 2), (True,), (-1,)):
            with patch.object(portfolio, "improve", return_value=choice):
                result = self.submit(state, "refill", True)
            self.assertEqual(result["verdict"], "rejected")
            self.assertEqual(state.best, 160)
        result = self.submit(state, "pair_in", True)
        self.assertEqual((result["verdict"], state.best), ("accepted", 220))
        self.assertGreater(result["gain"], 0)
        winner = state.program
        self.assertEqual(self.submit(state, "value")["verdict"], "unchanged")
        self.assertEqual(self.submit(state, "value_seed")["verdict"], "unchanged")
        self.assertEqual(state.program, winner)
        self.assertEqual(state.program.replay(state.case), state.solution)

    def test_replay_rejects_tampered_solution_or_cost(self):
        for field, value in [("solution", (0, 0, 1, 1, 1)), ("best", 15)]:
            run = search.run((JOBS,), None, mode="baseline", budget=1)
            setattr(run.states[0], field, value)
            with self.assertRaises(ValueError):
                run.record()

    def test_rejected_trial_is_charged_and_the_next_candidate_can_recover(self):
        with patch.object(portfolio, "construct", side_effect=[(), (0, 0, 1, 1, 1)]):
            run = search.run((JOBS,), None, mode="baseline", budget=2)
        self.assertEqual([row["verdict"] for row in run.trace], ["rejected", "accepted"])
        self.assertEqual(run.record()["results"][0]["objective"], 15)


class AllocationTests(TestCase):
    def setUp(self):
        mock = patch.object(search, "predict", side_effect=forecast)
        self.predict = mock.start()
        self.addCleanup(mock.stop)

    def test_coverage_precedes_adaptation_and_the_larger_gap_gets_the_next_trial(self):
        smaller = Task("small", Instance(2, (9, 6, 6, 5)))
        tasks = (smaller, PLATEAU)
        for mode in search.MODES:
            with self.subTest(mode=mode):
                run = search.run(tasks, None, mode=mode, budget=3)
                expected = [
                    "small",
                    "plateau",
                    "small" if mode in ("baseline", "A") else "plateau",
                ]
                self.assertEqual([row["task"] for row in run.trace], expected)
                self.assertEqual(sum(len(s.history) for s in run.states), 3)
                run.checked()

    def test_unassigned_task_retains_no_score_under_tight_budget(self):
        run = search.run((JOBS, PLATEAU), None, mode="baseline", budget=1)
        self.predict.assert_not_called()
        self.assertEqual(run.stop, "budget")
        untouched = run.record()["results"][1]
        for field in ("objective", "solution", "program"):
            self.assertIsNone(untouched[field])
        self.assertFalse(untouched["reached_bound"])

    def test_bounded_and_exhausted_are_distinct_and_do_not_burn_budget(self):
        done = search.run((JOBS,), None, mode="baseline", budget=20)
        self.assertEqual((done.stop, len(done.trace)), ("bound", 2))
        spent = search.run((PLATEAU,), None, mode="C", budget=90)
        self.assertEqual(spent.stop, "exhausted")
        attempts = [(r["edit"], r["operation"]) for r in spent.trace]
        self.assertEqual(len(set(attempts)), len(attempts))
        self.assertTrue(any(r["edit"] for r in spent.trace))
        self.assertEqual(spent.states[0].stale, len(attempts) - 1)

    def test_specialist_feedback_is_batch_local_and_changes_its_next_recommendation(
        self,
    ):
        state = State(PLATEAU, forecast(PLATEAU.case, None))
        action = Council().constructor.propose(state)
        search.Judge().trial(state, action, None, Clock())
        learner = Specialist()
        first = learner.propose(state)
        learner.observe(state, first, 0.0)
        self.assertNotEqual(learner.propose(state).operation, first.operation)
        learner.observe(state, first, 0.2)
        self.assertEqual(learner.propose(state).operation, first.operation)
        self.assertEqual(Specialist().propose(state), first)

    def test_limited_advisor_can_only_select_an_offered_action(self):
        adviser = Mock(tokens=0)
        adviser.choose.side_effect = [True, ValueError("invalid index"), 99999]
        run = search.run((PLATEAU,), None, budget=8, advisor=adviser, call_limit=3)
        self.assertEqual(adviser.choose.call_count, 3)
        self.assertEqual(run.advisor_stats["fallbacks"], 3)
        self.assertEqual(len(run.trace), 8)
        for row in run.trace:
            choices = [(p["operation"], p["edit"]) for p in row["offered"]]
            self.assertEqual(len(choices), len(set(choices)))
            self.assertEqual((row["operation"], row["edit"]), choices[0])
        run.checked()

    def test_many_proposals_only_consume_one_solver_invocation(self):
        with (
            patch.object(portfolio, "construct", wraps=portfolio.construct) as build,
            patch.object(portfolio, "improve", wraps=portfolio.improve) as edit,
        ):
            run = search.run((PLATEAU,), None, budget=7, mode="D")
        self.assertEqual(build.call_count + edit.call_count, len(run.trace))
        self.assertTrue(any(len(row["offered"]) > 1 for row in run.trace))
        run.checked()

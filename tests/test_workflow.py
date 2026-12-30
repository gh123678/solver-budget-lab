import unittest
from unittest.mock import patch

from solverlab.experiment import cases, compare, profiles, study, trace
from solverlab.scheduling import Instance
from solverlab.workflow import POLICIES, State, choose, run


class AllocationTests(unittest.TestCase):
    def setUp(self):
        self.case = Instance(2, (5, 5))
        self.dev = [(self.case,)] * 10

    def test_equal_budget_different_coverage(self):
        for policy in POLICIES:
            winners, log = run(self.dev, 10, policy)
            self.assertEqual(len(log), 10)
            self.assertEqual(
                sum(s.winner is not None for s in winners), 4 if policy == "serial" else 10
            )

    def test_policy_preference(self):
        states = [State(1, "a", 0.92), State(2, "a", 0.80), State(1, "a", 0.84)]
        self.assertEqual(choose(states, 3, "round_robin"), 0)
        self.assertEqual(choose(states, 3, "adaptive"), 1)
        self.assertEqual(choose(states, 3, "layered"), 2)
        self.assertEqual(choose(states + [State()], 3, "adaptive"), 3)

    def test_no_duplicate_pair_or_budget_overrun(self):
        for policy in POLICIES:
            states, log = run(self.dev, 30, policy)
            self.assertEqual(len({(x.task, x.candidate) for x in log}), 30)
            self.assertIsNone(choose(states, 3, policy))
            self.assertTrue(all(s.attempts == 3 for s in states))

    def test_invalid_budgets_and_empty_inputs(self):
        for b in (-1, 31, 0.5, True):
            with self.assertRaises(ValueError):
                run(self.dev, b, "adaptive")
        for bad in ([], [()]):
            with self.assertRaises(ValueError):
                run(bad, 0, "serial")
        with self.assertRaises(ValueError):
            run(self.dev, 1, "unknown")
        self.assertFalse(run(self.dev, 0, "adaptive")[1])

    def test_rejected_candidates_preserve_incumbent(self):
        def failed(_):
            raise TimeoutError

        portfolio = {
            "best": lambda _: (0, 1),
            "worse": lambda _: (0, 0),
            "incomplete": lambda _: (0,),
            "timeout": failed,
            "tie": lambda _: (1, 0),
        }
        states, log = run([(self.case,)], 5, "adaptive", portfolio)
        self.assertEqual(states[0].winner, "best")
        self.assertEqual([r.accepted for r in log], [True, False, False, False, False])
        self.assertEqual([log[2].error, log[3].error], ["ValueError", "TimeoutError"])

    def test_a_failure_on_one_case_rejects_the_entire_method(self):
        batches = [(self.case, Instance(2, (1, 2, 3)))]
        states, _ = run(batches, 1, "serial", {"wrong_size": lambda _: (0, 1)})
        self.assertIsNone(states[0].winner)

    def test_separate_streams_for_development_and_evaluation(self):
        specs = profiles(10)
        sample = cases(10, 0, specs[0], "dev")
        self.assertEqual(sample, cases(10, 0, specs[0], "dev"))
        self.assertTrue(set(sample).isdisjoint(cases(10, 0, specs[0], "test")))
        with patch("solverlab.experiment.optimum", side_effect=AssertionError):
            self.assertEqual(len(trace(10, 15, "adaptive")["trials"]), 15)

    def test_decisions_frozen_before_holdout(self):
        import solverlab.experiment as exp

        events = []
        original = exp.cases

        def observe(seed, task, spec, split):
            events.append(split)
            return original(seed, task, spec, split)

        advance = exp.selections

        def select(*args):
            for snapshot, event in advance(*args):
                events.append((args[3], event.step))
                yield snapshot, event

        with patch.object(exp, "cases", observe), patch.object(exp, "selections", select):
            compare(12, (10, 20))
        expected = [(p, s) for p in POLICIES for s in range(1, 21)]
        self.assertEqual(events, ["dev"] * 10 + expected + ["test"] * 10)

    def test_shared_prefixes_equal_uncached_runs(self):
        from solverlab.experiment import family, freeze

        domain = family("scheduling")
        budgets = (30, 12, 0, 20, 5, 15)
        for seed in [0, 7, 19]:
            dev = domain.draw(seed, domain.profiles(seed), "dev")
            states = freeze(domain, dev, budgets, POLICIES, ())
            for budget in budgets:
                for policy in POLICIES:
                    self.assertEqual(states[budget, policy], run(dev, budget, policy)[0])

    def test_no_repeated_deterministic_trials_and_no_cross_seed_cache(self):
        import solverlab.experiment as exp

        with patch.object(exp, "development_score", wraps=exp.development_score) as score:
            for seed in (3, 7):
                exp.compare(seed)
            self.assertEqual(score.call_count, 60)

    def test_shared_budget_invariants(self):
        rows = compare(17, (10, 20, 30))
        quality = {(r["policy"], r["budget"]): r["quality"] for r in rows}
        self.assertTrue(all(0 < value <= 1 for value in quality.values()))
        self.assertEqual(len({quality[p, 30] for p in POLICIES}), 1)
        for b in (10, 20):
            self.assertEqual(quality["round_robin", b], quality["layered", b])

    def test_repeated_run_is_deterministic(self):
        self.assertEqual(study(2, (12,)), study(2, (12,)))

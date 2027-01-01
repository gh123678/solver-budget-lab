"""Only provable capacity shortages may retire an accepted schedule."""

from dataclasses import asdict, replace
from itertools import combinations_with_replacement, product
from random import Random
from unittest import TestCase
from unittest.mock import patch

from optiagent import allocation, capacity, portfolio, scheduling, search
from optiagent.agents import State
from optiagent.domain import Task

JOBS = (4,) * 4 + (15,) * 4 + (21,) * 4 + (57, 65, 65, 65)


def sample():
    return Task("job", scheduling.Instance(5, JOBS))


class CapacityTests(TestCase):
    def test_every_small_feasible_peak_survives(self):
        seen = set()
        for n in range(1, 8):
            for p in combinations_with_replacement(range(1, 5), n):
                for m in (1, 2, 3):
                    c = scheduling.Instance(m, p)
                    # The first job can go on machine zero by symmetry.
                    opt = min(
                        scheduling.makespan(c, (0,) + a)
                        for a in product(range(m), repeat=n - 1)
                    )
                    for target in range(opt + 3):
                        proof = capacity.shortfall(c, target)
                        if proof:
                            seen.add(proof.rule)
                            self.assertLess(target, opt)
                            self.assertGreater(proof.required, proof.available)
                            self.assertEqual(proof.target, target)
        self.assertTrue({"largest", "total_room", "separate_machines", "common_unit"} <= seen)

    def test_rounding_never_rules_out_known_witness(self):
        rng = Random(7821)
        for scale in (1, 8192, 16384, 16385, 10**8, 10**30):
            for n in range(2, 12):
                for _ in range(8):
                    c = scheduling.Instance(
                        rng.randint(2, 5), tuple(rng.randint(1, scale + 4) for _ in range(n))
                    )
                    opt = scheduling.optimum(c)
                    for slack in (0, 1, scale):
                        self.assertIsNone(capacity.shortfall(c, opt + slack))
            large = scheduling.Instance(5, tuple(w * scale for w in JOBS))
            proof = capacity.shortfall(large, 83 * scale)
            self.assertEqual(proof.rule, "reachable_load")
            self.assertLessEqual(proof.target // proof.unit, 16384)
            self.assertIsNone(capacity.shortfall(large, 84 * scale))

    def test_no_conclusion_is_allowed_on_impossible_targets(self):
        # Each machine separately can fill its capacity with the same rare jobs.
        c = scheduling.Instance(3, (2, 2, 2, 2, 2, 2, 2, 1))
        self.assertEqual(scheduling.optimum(c), 6)
        self.assertIsNone(capacity.shortfall(c, 5))
        for invalid in (-1, 0.5, True):
            with self.assertRaises(ValueError):
                capacity.shortfall(c, invalid)

    def test_skip_only_after_a_verified_improvement(self):
        task = sample()
        self.assertEqual(task.case.count_bound, 83)
        proof = capacity.Shortfall(83, "reachable_load", 1, 160, 155)
        for mode in allocation.ALLOCATORS:
            with patch.object(scheduling, "optimum", side_effect=AssertionError):
                result = search.run((task,), None, mode=mode, budget=8)
                self.assertEqual(len(result.trace), 1)
                self.assertEqual(result.trace[0]["load_proof"], asdict(proof))
                row = result.record()["results"][0]
                self.assertEqual(row["load_proof"], asdict(proof))
                self.assertEqual((row["objective"], row["bound"]), (84, 84))
                self.assertTrue(row["reached_bound"])
                self.assertIsNone(allocation.next_action(result.states[0]))
            result.states[0].load_proof = replace(proof, available=151)
            with self.assertRaisesRegex(ValueError, "capacity proof"):
                result.checked()

    def test_no_proof_for_late_or_invalid_trials(self):
        judge = search.Judge()
        for broken in (False, True):
            s = State(sample(), None, use_counts=True)
            kwargs = {"return_value": ()} if broken else {"wraps": portfolio.construct}
            with patch.object(portfolio, "construct", **kwargs):
                event = judge.trial(
                    s, allocation.next_action(s), 2, iter((0, 1 if broken else 3)).__next__
                )
            self.assertEqual(event["verdict"], "rejected" if broken else "late")
            self.assertIsNone(s.load_proof)
            self.assertIsNone(s.solution)
            self.assertNotIn("load_proof", event)
            self.assertEqual(s.limit, 83)

    def test_skip_probing_unranked_or_unchanged_answers(self):
        action = search.Proposal("fixed", "bounded_fit", False, 0.0)
        c = sample()
        with patch.object(capacity, "shortfall", side_effect=AssertionError):
            unranked = State(c, None)
            event = search.Judge().trial(unranked, action, None, lambda: 0)
            self.assertEqual(event["verdict"], "accepted")
            self.assertIsNone(unranked.load_proof)
        s = State(c, None, use_counts=True)
        with patch.object(capacity, "shortfall", return_value=None):
            search.Judge().trial(s, action, None, lambda: 0)
        with patch.object(capacity, "shortfall", side_effect=AssertionError):
            event = search.Judge().trial(s, action, None, lambda: 0)
            self.assertEqual(event["verdict"], "unchanged")
            self.assertIsNone(s.load_proof)

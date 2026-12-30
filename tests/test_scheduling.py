import itertools
import random
import unittest

from solverlab.scheduling import (
    SOLVERS,
    Instance,
    local_search,
    longest_first,
    makespan,
    optimum,
)


def exhaustive(instance):
    """Independent scoring for every possible job-to-machine mapping."""
    machines = range(instance.machines)
    best = sum(instance.jobs)
    for plan in itertools.product(machines, repeat=len(instance.jobs)):
        peak = max(
            sum(p for p, dest in zip(instance.jobs, plan, strict=True) if dest == m)
            for m in machines
        )
        best = min(best, peak)
    return best


class ScheduleTests(unittest.TestCase):
    def test_pruned_search_finishes_at_a_local_optimum(self):
        rng = random.Random(72)
        for machines in (2, 3, 4):
            for _ in range(40):
                case = Instance(machines, tuple(rng.randint(1, 25) for _ in range(11)))
                plan = local_search(case)
                result = makespan(case, plan)
                self.assertLessEqual(result, makespan(case, longest_first(case)))
                # Enumerate even moves the fast search discards without ranking.
                for i, j in itertools.combinations(range(len(plan)), 2):
                    candidate = list(plan)
                    candidate[i], candidate[j] = candidate[j], candidate[i]
                    self.assertGreaterEqual(makespan(case, tuple(candidate)), result)
                for i, dest in itertools.product(range(len(plan)), range(case.machines)):
                    candidate = plan[:i] + (dest,) + plan[i + 1 :]
                    self.assertGreaterEqual(makespan(case, candidate), result)

    def test_bad_input(self):
        for machines, jobs in ((0, (1,)), (2, ()), (1, (0,)), (1, (True,)), (2, (3.5,))):
            with self.subTest(machines=machines, jobs=jobs), self.assertRaises(ValueError):
                Instance(machines, jobs)

    def test_missing_extra_and_invalid_assignments(self):
        case = Instance(2, (3, 6))
        for plan in ((0,), (0, 1, 1), (0, 2), (0, -1), (1, False), (0, 1.0), None):
            with self.subTest(plan=plan), self.assertRaises(ValueError):
                makespan(case, plan)

    def test_reference_against_complete_enumeration(self):
        rng = random.Random(804)
        for m in (1, 2, 3):
            for n in range(1, 8):
                case = Instance(m, tuple(rng.randint(1, 8) for _ in range(n)))
                with self.subTest(case=case):
                    self.assertEqual(optimum(case), exhaustive(case))
                    self.assertLessEqual(case.lower_bound, optimum(case))

    def test_swap_can_improve_lpt(self):
        case = Instance(2, (3, 3, 2, 2, 2))
        self.assertEqual(makespan(case, longest_first(case)), 7)
        self.assertEqual(makespan(case, local_search(case)), 6)
        self.assertEqual(optimum(case), 6)

    def test_schedule_order_and_objective(self):
        case = Instance(2, (2, 5, 2, 4))
        self.assertEqual(makespan(case, (0, 1, 0, 1)), 9)
        for solver in SOLVERS.values():
            self.assertGreaterEqual(makespan(case, solver(case)), 7)

    def test_extra_machines_and_single_machine(self):
        for case, target in [(Instance(6, (4, 7, 8)), 8), (Instance(1, (4, 7, 8)), 19)]:
            for solver in SOLVERS.values():
                self.assertEqual(makespan(case, solver(case)), target)

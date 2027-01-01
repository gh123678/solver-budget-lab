"""Independent online schedules guard the offline comparison shortcut."""

from collections import Counter
from dataclasses import asdict, replace
from unittest import TestCase
from unittest.mock import patch

from optiagent import allocation, comparison, domain, experiment, learning, model, search
from optiagent.scenarios import scenario


def live(tasks, mode, policy, budget):
    output = search.run(
        comparison.fresh(tasks), None, mode=mode, budget=budget, allocator=policy
    ).checked()
    return [
        (e["task"], e["operation"], e["step"], e["verdict"], e["objective"], e["best"])
        for e in output.trace
    ]


def selectors():
    return [
        ("focus", None),
        ("learned", allocation.default_allocator()),
        ("recent", None),
        ("learned", allocation.base_allocator()),
        ("gap", None),
    ]


class ComparisonTests(TestCase):
    def test_every_observation_and_total_match_separate_solves_in_either_order(self):
        for index, group in enumerate((*experiment.GROUPS, "small")):
            tasks = (
                domain.batch("test", 123)
                if group == "small"
                else scenario("probe", 131 + index, group)
            )
            cap = 27
            references = [live(tasks, mode, w, cap) for mode, w in selectors()]
            seen = Counter()
            for path in references:
                seen |= Counter(e[0] for e in path)
            for reverse in (False, True):
                pool = comparison.Comparison(tasks)
                order = list(zip(selectors(), references, strict=True))
                for (mode, weights), expected in order[::-1] if reverse else order:
                    for limit in (cap, 9, 11, 14, 21):
                        self.assertEqual(pool.play(mode, weights, limit), expected[:limit])
                self.assertEqual(pool.executed, sum(seen.values()))

    def test_repeated_prefix_uses_no_new_trials_or_information(self):
        tasks = scenario("probe", 5108, "shifted")
        pool = comparison.Comparison(tasks)
        self.assertEqual(pool.executed, 0)
        policy = allocation.default_allocator()
        long = pool.play("learned", policy, 32)
        expected = live(tasks, "learned", policy, 12)
        self.assertEqual(pool.executed, len(long))
        with patch.object(pool.judge, "trial", side_effect=AssertionError):
            self.assertEqual(pool.play("learned", policy, 12), expected)
            self.assertEqual(pool.play("learned", policy, 32), long)
        self.assertEqual(pool.executed, len(long))
        other = comparison.Comparison(tasks)
        self.assertEqual(other.executed, 0)
        self.assertEqual(other.play("learned", policy, 12), expected)

    def test_refs_and_challenger_keep_the_same_visible_features(self):
        tasks = scenario("probe", 22, "balanced")
        pool = comparison.Comparison(tasks)
        calls = []
        priority = allocation.priority

        def watch(mode, kind, x, policy, **options):
            calls.append((mode, kind, x))
            return priority(mode, kind, x, policy, **options)

        with patch.object(allocation, "priority", side_effect=watch):
            for mode, weights in selectors():
                calls.clear()
                live(tasks, mode, weights, 24)
                online = list(calls)
                calls.clear()
                pool.play(mode, weights, 24)
                # The online queue may also score a spent task whose
                # exhaustion is discovered when it is next popped.
                it = iter(online)
                for item in calls:
                    self.assertIn(item, it)

    def test_policy_only_sees_its_own_prefix_after_a_deeper_rollout(self):
        tasks = scenario("probe", 61, "single")
        pool = comparison.Comparison(tasks)
        pool.play("focus", None, 42)
        # Future scores on other paths must never enter a fresh initial ordering.
        for p in pool.paths:
            for j in range(1, len(p.entries)):
                p.entries[j] = None
        self.assertEqual(pool.play("gap", None, 9), live(tasks, "gap", None, 9))

    def test_early_termination_and_input_order_break_ties(self):
        trivial = tuple(
            domain.Task(str(j), domain.scheduling.Instance(2, (7, 7, 7))) for j in range(3)
        )
        p = comparison.Comparison(trivial)
        for mode, weights in selectors():
            self.assertEqual(len(p.play(mode, weights, 20)), 3)
        self.assertEqual(p.executed, 3)
        c = domain.tour.generate(1493, True)
        tasks = tuple(domain.Task(t, c) for t in ("c", "a", "b"))
        p = comparison.Comparison(tasks)
        for mode, weights in selectors():
            self.assertEqual(p.play(mode, weights, 40), live(tasks, mode, weights, 40))

    def test_checks_are_charged_and_legacy_strategy_runs_directly(self):
        tasks = scenario("probe", 4333, "noisy")
        controls = {
            "focus": ("focus", None),
            "recent": ("recent", None),
            "D": ("D", None),
            "base": ("learned", allocation.base_allocator()),
            "candidate": ("learned", allocation.default_allocator()),
        }
        advisor = model.read_model()
        with patch.object(experiment, "run", wraps=search.run) as direct:
            scores, total, reused, extra = experiment._compare(tasks, controls, advisor)
        self.assertEqual([v.kwargs["mode"] for v in direct.call_args_list], ["learned", "D"])
        expected = 0
        for key, (mode, w) in controls.items():
            old, charged = experiment._prefixes(tasks, mode, advisor, w)
            expected += charged
            self.assertEqual(scores[key], old)
        self.assertEqual(total, expected)
        self.assertGreaterEqual(reused, 2 * len(tasks))
        self.assertLess(extra, reused)
        self.assertGreaterEqual(total - reused + extra, 3 * len(tasks))

    def test_rejects_unsupported_or_corrupt_comparisons(self):
        t = scenario("probe", 2111, "structured")
        for tasks in ((), (t[0], t[0])):
            with self.assertRaises(ValueError):
                comparison.Comparison(tasks)
        pool = comparison.Comparison(t)
        for m, w, b in (
            ("D", None, 12),
            ("learned", None, 12),
            ("focus", {}, 13),
            ("gap", None, 8),
            ("recent", None, 12.0),
            ("gap", None, 10_001),
        ):
            with self.assertRaises(ValueError):
                pool.play(m, w, b)
        with (
            patch.object(pool.judge, "trial", return_value={"verdict": "late"}),
            self.assertRaisesRegex(ValueError, "Invalid verification"),
        ):
            pool.play("gap", None, 9)
        pool.play("gap", None, 9)
        first = pool.paths[0].entries[0]
        pool.paths[0].entries[0] = replace(first, event=first.event._replace(best=0))
        with self.assertRaisesRegex(ValueError, "recipe"):
            pool.play("focus", None, 9)

    def test_mismatch_against_live_solver_cannot_select_a_policy(self):
        tasks = scenario("probe", 6022, "single")
        plans = {"candidate": ("learned", allocation.default_allocator())}
        with patch.object(comparison.Comparison, "play", return_value=[]):
            with self.assertRaisesRegex(ValueError, "independent candidate"):
                experiment._compare(tasks, plans, None)

    def test_only_the_selected_task_needs_to_be_ranked_again(self):
        tasks = scenario("probe", 211, "noisy")
        paths = tuple(learning.observe(t) for t in tasks)
        slots = (4, 0, 4, 19, 8, 122)
        for mode, policy in selectors():
            pos = [0] * len(paths)
            curve = [0.0]
            for _ in range(max(slots)):
                active = [j for j, p in enumerate(paths) if pos[j] < len(p.rewards)]
                gain = 0.0
                if active:

                    def rank(j, mode=mode, pos=pos, policy=policy):
                        p = paths[j]
                        score = allocation.priority(
                            mode, p.kind, p.observations[pos[j]], policy
                        )
                        return score, -pos[j], -j

                    winner = max(active, key=rank)
                    gain = paths[winner].rewards[pos[winner]]
                    pos[winner] += 1
                curve.append(curve[-1] + gain)
            with patch.object(learning, "priority", wraps=allocation.priority) as ranker:
                values = learning.replay(paths, mode, policy, slots)
                self.assertEqual(values, tuple(curve[t] for t in slots))
                self.assertEqual(ranker.call_count, sum(len(p.rewards) for p in paths))
            self.assertEqual(learning.replay((), mode, policy, slots), (0.0,) * len(slots))

    def test_bounds_and_neighbor_indexes_are_never_shared(self):
        tasks = scenario("probe", 9442, "shifted")
        a, b = comparison.fresh(tasks), comparison.fresh(tasks)
        for t in a:
            domain.bound(t.case)
            if isinstance(t.case, domain.tour.Tour):
                self.assertIs(
                    t.case.distances, next(u.case.distances for u in tasks if u.name == t.name)
                )
        for sample in (b, comparison.fresh(a), tasks):
            for t in sample:
                self.assertEqual(set(vars(t.case)), set(asdict(t.case)))

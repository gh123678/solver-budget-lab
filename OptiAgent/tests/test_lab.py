"""Long-running experiment boundaries and immutable local progress."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from optiagent import allocation as al
from optiagent import domain, experiment, lab, learning
from optiagent.scenarios import scenario


def proposal(start, size, incumbent, rehearse, seen, previous_fit):
    return {
        "choice": "h1",
        "policy": {
            "fields": list(al.FIELDS),
            "format": "optia-gain-1",
            "depth": 12,
            "horizon": 1,
            "training_ids": [al.digest(["fit", start])],
            "trees": {key: 0.01 for key in domain.FAMILIES},
        },
        "selected_ids": [al.digest(["select", start])],
        "rehearse": [start],
    }


def evidence(delta):
    return {
        "log_pct": delta,
        "interval": [delta - 0.01, delta + 0.01],
        "small": 0.0,
        "groups": {"noisy": delta, "balanced": delta},
        "budgets": {"15": delta},
        "families": {"tour": delta},
    }


def challenge(start, size, candidate, incumbent, model, seen):
    rows = {"focus": evidence(0.1)}
    if incumbent is not None:
        rows["previous"] = evidence(-0.1)
    return {
        "against": rows,
        "reasons": experiment.decision(rows),
        "check_ids": [al.digest(["check", start])],
    }


class LabTests(TestCase):
    def test_seed_namespaces_and_unique_cases(self):
        with self.assertRaises(ValueError):
            scenario("test", 0)
        with self.assertRaises(ValueError):
            scenario("fit", 0, "unknown")
        seen = set()
        for split in ("fit", "select", "check", "probe"):
            for group in experiment.GROUPS:
                tasks = scenario(split, 5, group)
                self.assertEqual(tasks, scenario(split, 5, group))
                self.assertEqual(len(tasks), 9)
                experiment._claim([domain.signature(x.case) for x in tasks], seen)
        for both in (["x", "x"], [next(iter(seen))]):
            with self.assertRaises(ValueError):
                experiment._claim(both, seen)

    def test_fit_reuse_and_selection_boundaries(self):
        # Substitute short streams to trace which synthetic batches train a challenger.
        events = []

        def small(split, index, group):
            events.append((split, index, group))
            return tuple(
                learning.Stream(
                    k,
                    al.digest([split, index, group, k]),
                    ((0.25, 1, 0, 0.0, 0.0, 20, 0.1, 0.0, 0.0, 0, 0, 0, 0, 0, 0, 0),),
                    (0.02,),
                    2,
                )
                for k in domain.FAMILIES
            )

        with patch.object(experiment, "_trajectories", side_effect=small):
            result = experiment.propose(1000, 12, None, [2], set(), set())
        self.assertEqual(len(events), 49 + len(experiment.GROUPS) * 6)
        self.assertEqual({k for k, _, _ in events}, {"fit", "select"})
        fit = {
            al.digest([s, i, g, k]) for s, i, g in events if s == "fit" for k in domain.FAMILIES
        }
        self.assertEqual(
            set(result["policy"]["training_ids"]),
            fit | set(al.base_allocator()["training_ids"]),
        )
        self.assertTrue(fit.isdisjoint(result["selected_ids"]))
        self.assertEqual(result["fit_attempts"], 49 * 3 * 2)
        with (
            patch.object(experiment, "_trajectories", side_effect=small),
            self.assertRaisesRegex(ValueError, "Repeated"),
        ):
            experiment.propose(1000, 12, None, [], set(result["selected_ids"]), set())

    def test_initial_policy_is_pinned_and_survives_failed_rounds(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            workspace = root / "lab"
            src = root / "my-allocator.json"
            original = proposal(12345, 12, None, [], set(), set())["policy"]
            lab._write(src, original)
            guide = workspace / "initial.json"
            with (
                patch.object(experiment, "propose", side_effect=proposal) as build,
                patch.object(experiment, "challenge", side_effect=challenge),
            ):
                leader = lab.learn(
                    workspace, size=12, progress=lambda _: None, start_allocator=src
                )
                self.assertEqual(leader, guide)
                self.assertEqual(build.call_args.args[2], original)
                self.assertEqual(al.read_allocator(leader), original)
                src.write_bytes(b"{}")
                self.assertEqual(
                    lab.learn(workspace, through=2, size=12, progress=lambda _: None), guide
                )
            changed = proposal(12346, 12, None, [], set(), set())["policy"]
            src.write_text(al.canonical(changed), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "Conflicting checkpoint"):
                lab.learn(workspace, size=12, start_allocator=src)
            self.assertEqual(al.read_allocator(guide), original)
            guide.write_text(al.canonical(changed), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "Conflicting checkpoint"):
                lab.learn(workspace, size=12)

    def test_initial_fit_identifiers_may_not_reappear_in_selection(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "my-allocator.json"
            policy = proposal(12, 12, None, [], set(), set())["policy"]
            policy["training_ids"] = [al.digest(["select", 0])]
            lab._write(src, policy)
            with (
                patch.object(experiment, "propose", side_effect=proposal),
                patch.object(experiment, "challenge", side_effect=AssertionError),
                self.assertRaisesRegex(ValueError, "Training case used for development"),
            ):
                lab.learn(root / "lab", size=12, progress=lambda _: None, start_allocator=src)

    def test_interrupted_challenge_resume_preserves_leader_and_decisions(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)

            def run(n):
                return lab.learn(base, n, size=12, progress=lambda _: None)

            with (
                patch.object(experiment, "propose", side_effect=proposal),
                patch.object(experiment, "challenge", side_effect=InterruptedError),
                self.assertRaises(InterruptedError),
            ):
                run(1)
            saved = base / "round-0001" / "proposal.json"
            self.assertTrue(saved.is_file())
            self.assertFalse(saved.with_name("outcome.json").exists())
            with (
                patch.object(experiment, "propose", side_effect=AssertionError),
                patch.object(experiment, "challenge", side_effect=challenge),
            ):
                leader = run(1)
            self.assertEqual(leader, saved.with_name("allocator.json"))
            with (
                patch.object(experiment, "propose", side_effect=proposal) as proposal_call,
                patch.object(experiment, "challenge", side_effect=challenge),
            ):
                self.assertEqual(run(2), leader)
                self.assertEqual(proposal_call.call_args.args[3], [0])
                self.assertEqual(proposal_call.call_args.args[2], al.read_allocator(leader))

            def snapshot():
                return {p.name + p.parent.name: p.read_bytes() for p in base.rglob("*.json")}

            frozen = snapshot()
            with (
                patch.object(experiment, "propose", side_effect=AssertionError),
                patch.object(experiment, "challenge", side_effect=AssertionError),
            ):
                self.assertEqual(run(2), leader)
            self.assertEqual(snapshot(), frozen)
            with self.assertRaisesRegex(ValueError, "Conflicting"):
                lab.learn(base, 2, size=13)
            row = json.loads(saved.read_bytes())
            row["body"]["choice"] = "modified"
            saved.write_text(json.dumps(row), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "Broken checkpoint"):
                run(2)

    def test_gate_requires_evidence_and_preserves_minorities(self):
        self.assertFalse(experiment.decision({"focus": evidence(0.1)}))
        checks = [("groups", "shifted"), ("families", "schedule"), ("budgets", "21")]
        for group, key in checks:
            row = evidence(0.1)
            row[group][key] = -0.04
            self.assertIn(
                "previous/" + group + "/" + key, experiment.decision({"previous": row})
            )
        for delta in (-0.005, 0.001, 0.009):
            self.assertIn("focus/inconclusive", experiment.decision({"focus": evidence(delta)}))
        row = evidence(0.1)
        row["small"] = -0.02
        self.assertIn("D/small", experiment.decision({"D": row}))
        # Order changes on a canonical-JSON round trip must never alter a rejection.
        rows = {"previous": evidence(-0.1), "focus": evidence(-0.1)}
        self.assertEqual(
            experiment.decision(rows), experiment.decision(json.loads(al.canonical(rows)))
        )

    def test_declines_conflicting_paths_and_invalid_parameters(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for kwargs in ({"size": 1}, {"through": True}, {"series": 1000}):
                with self.assertRaises(ValueError):
                    lab.learn(root, **kwargs)
            dest = root / "mine.txt"
            dest.write_text("existing", encoding="utf8")
            with self.assertRaises(ValueError):
                lab.learn(root)
            with self.assertRaises(ValueError):
                lab._write(dest, {"other": 20})
            self.assertEqual(dest.read_bytes(), b"existing")

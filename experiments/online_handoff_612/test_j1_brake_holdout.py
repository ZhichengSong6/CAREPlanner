"""The prospective V1 bins, interventions, and physical evidence identities."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from audit_g2_material import audit
from brake_start_trials import EDGES, STUDY
from j1_brake_holdout import (
    MODES,
    REPEATS,
    SEEDS,
    W,
    check_collect,
    enrolled_source,
    local_witness,
    motion_key,
    register,
    unique_sources,
)
from round9_physical_sources import Trial, groups
from run_round8_regression import load


class HoldoutTests(unittest.TestCase):
    def test_bin_modes_are_drawn_before_exposure(self):
        root = W.parents[1]
        if not (root / STUDY / "612_round9/i1/gate.json").is_file():
            self.skipTest("Archived robot model unavailable")
        design = register(root, "independent_v1")
        table = load(Path(design["model_file"]))
        by_strata = Counter()
        for r in design["rows"]:
            link, b, mode = r["target_link"], r["target_link_bin"], r["kind"]
            peak, phase = r["peak_rad_s"], r["planned_trigger_phase_s"]
            ramp = peak / r["acceleration"]
            if mode == "start_stop":
                self.assertLess(phase, ramp)
                desired = phase * r["acceleration"]
            else:
                self.assertGreater(phase, ramp)
                self.assertLess(phase, ramp + r["plateau_s"])
                desired = peak
            v = np.abs(r["direction"]) @ table["links"][link]["lever_m"] * desired
            self.assertAlmostEqual(v, r["target_at_intervention_mps"])
            self.assertEqual(np.searchsorted(EDGES, v), b)
            self.assertEqual(motion_key(r), r["motion_sha256"])
            by_strata[link, b, mode] += 1
        self.assertEqual(sorted(by_strata.values()), [REPEATS] * 14)
        self.assertGreaterEqual(len(design["rows"]), 200)
        self.assertEqual({m for _, _, m in by_strata}, set(MODES))
        self.assertNotEqual(*SEEDS.values())
        self.assertEqual(
            len({r["motion_sha256"] for r in design["rows"]}), len(design["rows"])
        )

    def test_no_replay_or_duplicate_owner_qualifies(self):
        one = {"raw_control_sha256": "a", "session": "first", "actual_owner_ns": 7}
        unique_sources([one], ["old"])
        for second, old in (
            (dict(one, raw_control_sha256="b"), []),
            (dict(one, actual_owner_ns=8), []),
            (dict(one, actual_owner_ns=8, raw_control_sha256="c"), ["a"]),
        ):
            with self.assertRaises(ValueError):
                unique_sources([one, second], old)

    def test_collect_requires_original_enrolment_and_no_prior_artifacts(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            trial = out / "independent_v1"
            trial.mkdir()
            model = out / "model"
            model.write_text("frozen")
            protocol = out / "validation_protocol.json"
            protocol.write_text("{}")
            digest = lambda f: hashlib.sha256(f.read_bytes()).hexdigest()
            design = trial / "design.json"
            data = dict(
                schema="care_j1_prospective_braking_v1",
                cohort=trial.name,
                seed=SEEDS[trial.name],
                model_file=str(model),
                model_sha256=digest(model),
                first_round_protocol_sha256=digest(protocol),
                rows=[{}],
            )
            design.write_text(json.dumps(data))
            (trial / "design.sha256").write_text(digest(design))
            (trial / "trials").mkdir()
            record = trial / "trials/0000.json"
            record.write_text("{}")
            with self.assertRaisesRegex(ValueError, "already started"):
                check_collect(out, trial.name)
            record.unlink()
            check_collect(out, trial.name)
            receipt = (trial / "pre_exposure.json").read_bytes()
            check_collect(out, trial.name)
            self.assertEqual((trial / "pre_exposure.json").read_bytes(), receipt)
            model.write_text("mutated")
            with self.assertRaisesRegex(ValueError, "changed"):
                check_collect(out, trial.name)
            design.write_text("{}")
            with self.assertRaises((KeyError, ValueError)):
                check_collect(out, trial.name)

    def test_prospective_repair_cannot_be_validated_without_original_events(self):
        source = W.parents[1] / STUDY / "612_round9/i1"
        if not source.is_dir():
            self.skipTest("Archived physical model unavailable")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            i1 = root / STUDY / "612_round9/i1"
            i1.parent.mkdir(parents=True)
            i1.symlink_to(source, target_is_directory=True)
            with self.assertRaises(FileNotFoundError):
                enrolled_source(root, "independent_after_repair")

    def test_recorded_contradiction_recovers_same_material_point(self):
        root = W.parents[1]
        study = root / STUDY
        i1 = study / "612_round9/i1"
        if not (i1 / "material_coordinates.json").is_file():
            self.skipTest("Historical ODE archive not installed")
        rows = load(i1 / "material_coordinates.json")["worst_per_trial"]
        old = next(r for r in rows if r["cohort"] == "independent" and r["index"] == 71)
        folder = next(c for c in groups(root, False) if c.name == old["cohort"])
        source = folder / "trials" / f"{old['index']:04d}.json"
        tr = Trial(folder, source)
        model = load(study / "612_round7/g1/brake_start_envelope.json")
        reviewed = audit((folder, source, model), trial=tr)
        witness = max(reviewed["overruns"], key=lambda e: e["lower_excess_m"])
        self.assertEqual(
            (witness["source_ns"], witness["target_ns"]),
            (old["source_ns"], old["target_ns"]),
        )
        found = local_witness(tr, witness)
        self.assertAlmostEqual(old["lower_excess_m"], witness["lower_excess_m"])
        np.testing.assert_allclose(
            found["material_point_local_m"], old["point_in_link_m"], atol=1e-11
        )


if __name__ == "__main__":
    unittest.main()

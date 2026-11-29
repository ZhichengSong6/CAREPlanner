"""Check that a bounded H5 recording follows only its accepted native owner."""

import json
import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, mock

import directed_episode_watch as watch
from run_round8_directed import validated_phase


class DirectedRecordingTest(TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.spec = Path(directory.name) / "view.json"
        self.spec.write_text("{}")
        for patch in (
            mock.patch.dict(os.environ, CARE_ORACLE_STEP_FILE=str(self.spec)),
            mock.patch.object(watch.rospy, "Subscriber"),
        ):
            patch.start()
            self.addCleanup(patch.stop)
        self.clock = self.enter_patch(mock.patch.object(watch.time, "monotonic"))
        self.clock.return_value = 1.0
        self.window = {"valid": True, "start_monotonic_s": 1.0}

    def enter_patch(self, patch):
        value = patch.start()
        self.addCleanup(patch.stop)
        return value

    def test_only_an_accepted_path_can_end_this_window(self):
        w = watch.DirectedWindow()
        w.path(SimpleNamespace(data='{"event":"returned_to_normal"}'))
        w.native(SimpleNamespace(data="event=request_normal"))
        self.assertIsNone(w.start)
        w.native(SimpleNamespace(data="event=started observation_token=a"))
        w.native(SimpleNamespace(data="event=finished observation_token=b"))
        self.assertIsNone(w.end)
        w.path(
            SimpleNamespace(
                data=json.dumps(
                    dict(event="returned_to_normal", token="a", reason="refused")
                )
            )
        )
        self.clock.return_value = 1.4
        w.native(SimpleNamespace(data="event=timeout observation_token=a"))
        self.assertTrue(w.finished(self.window))
        self.assertEqual(self.window["directed_termination"], "refused")
        self.assertEqual(self.window["observation_token"], "a")
        self.assertNotIn("qualified_task", self.window)

    def test_no_offer_finishes_only_inside_an_armed_window(self):
        w = watch.DirectedWindow()
        self.clock.return_value = 12.0
        self.assertFalse(w.finished(dict(valid=False)))
        self.assertFalse(w.finished(self.window))
        self.clock.return_value = 12.4
        self.assertTrue(w.finished(self.window))
        self.assertEqual(self.window["directed_termination"], "no_accepted_offer")

    def test_sequence_deadline_is_relative_to_accepted_offer(self):
        self.spec.write_text('{"experiment":"target_sequence"}')
        w = watch.DirectedWindow()
        self.clock.return_value = 5.0
        w.native(SimpleNamespace(data="event=request_normal observation_token=k"))
        self.clock.return_value = 24.9
        self.assertFalse(w.finished(self.window))
        self.clock.return_value = 25.0
        self.assertFalse(w.finished(self.window))
        self.clock.return_value = 25.4
        self.assertTrue(w.finished(self.window))
        self.assertEqual(self.window["directed_termination"], "directed_timeout")

    def test_phase_trial_requires_the_same_independently_validated_table(self):
        folder = self.spec.parent
        path = folder / "phase_envelope.json"
        path.write_text("calibration fixture")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        model = dict(model_sha256=digest)
        (folder / "freeze.json").write_text(json.dumps(model))
        (folder / "native_phase_parity.json").write_text(
            json.dumps(dict(model, K2=True))
        )
        independent = folder / "independent_validation.json"
        for k in ("K1", "K3"):
            evidence = dict(model, K1=True, K3=True)
            evidence[k] = False
            independent.write_text(json.dumps(evidence))
            with self.assertRaisesRegex(ValueError, "independent_validation"):
                validated_phase(folder)
        independent.write_text(json.dumps(dict(model, K1=True, K3=True)))
        self.assertEqual(validated_phase(folder), (path, digest))
        path.write_text("new calibration")
        with self.assertRaisesRegex(ValueError, "freeze"):
            validated_phase(folder)

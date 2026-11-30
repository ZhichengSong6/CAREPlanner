import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from round11_runtime import keep_recording_after_directed_session
from run_round11_directed import checked_scope
from run_round9_directed import paths


class DirectedContract(unittest.TestCase):
    def test_clock_boundary_uses_native_pairs_despite_a_rounded_float_duration(self):
        from round11_dual_clock import registered_cutoff
        clock = dict(arm_clock_ns=10_000_000_000, target_sim_duration_s=60.00000000000001,
                     cutoff_ros_ns=70_000_000_000, clock_domain="sim", arm_monotonic_ns=100_000_000_000,
                     cutoff_bracket=[[69_990_000_000, 164_990_000_000, 1],[70_001_000_000, 165_002_000_000, 2]])
        result = registered_cutoff(clock)
        self.assertTrue(result["rtf_interval"][0] <= 60/65 <= result["rtf_interval"][1])
        self.assertEqual(result["exact_elapsed_sim_s"], 60)
        self.assertIsNone(registered_cutoff(dict(clock, cutoff_bracket=[])))

    def test_registered_scope_and_cell(self):
        with TemporaryDirectory() as area, patch.dict(os.environ, CARE_ROUND11_DIRECTED_RESULTS="true"):
            folder = Path(area)
            with self.assertRaises(ValueError):
                checked_scope(folder)
            (folder / "scope_decision.json").write_text(json.dumps(dict(approved_mode="handoff_diagnostic_only")))
            self.assertTrue(checked_scope(folder))
            self.assertEqual(paths(folder, "c")[1].name, "d")
            with self.assertRaises(ValueError):
                paths(folder, "b")

    def test_formal_capture_outlives_original_directed_timeout_and_preserves_contact_abort(self):
        src = """def run(directed_window, window, contact):
    for t in range(61):
        window["t"] = t
        scene_guard_abort = t == contact
        if directed_window.finished(window) and not scene_guard_abort:
            break
        if scene_guard_abort:
            return "contact", t
    return "complete", t
"""
        funcs = {}
        exec(compile(keep_recording_after_directed_session(src), "private-cohort-window", "exec"), funcs)

        class Session:
            def __init__(self):
                self.calls = 0

            def finished(self, window):
                self.calls += 1
                if window["t"] >= 20:
                    window["directed_termination"] = "certified_path_invalidated"
                    return True
                return False

        directed = Session()
        scope = {}
        self.assertEqual(funcs["run"](directed, scope, 80), ("complete", 60))
        self.assertEqual(directed.calls, 21)
        self.assertEqual(scope["directed_termination"], "certified_path_invalidated")
        self.assertEqual(funcs["run"](Session(), {}, 23), ("contact", 23))

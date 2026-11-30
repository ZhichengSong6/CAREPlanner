from collections import Counter
from pathlib import Path
import tempfile
import unittest

from round11_protocol import GROUND_FLAGS, GROUND_PATHS, SEED, schedule, verify_ground


class Comparisons(unittest.TestCase):
    def test_main_and_development_enrollments_preserve_the_paired_controls(self):
        rows = schedule(20267014)
        self.assertEqual(
            Counter(r["kind"] for r in rows),
            {"main": 27, "development": 12, "liveness": 3},
        )
        main = [r for r in rows if r["stage"] == "b" and r["kind"] == "main"]
        self.assertEqual(
            Counter(r["group"] for r in main),
            {g: 3 for g in ("B0", "B0s", "B1", "B2", "B3", "B4", "B5", "B6")},
        )
        for r in main:
            self.assertEqual(r["seed"], 20267014 if r["group"] == "B0s" else SEED)
            self.assertEqual((r["case"], r["scene"]), ("014", "baseline"))
        group = {r["group"]: r for r in main if r["repeat"] == 1}
        for a, b in (("B0", "B1"), ("B2", "B3"), ("B5", "B6")):
            self.assertEqual(group[a]["pipeline"], group[b]["pipeline"])
            self.assertNotEqual(group[a]["known_ground"], group[b]["known_ground"])

    def test_ground_configuration_checks_both_consumers_and_the_actual_geometry(self):
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "geometry"
            f.write_text("source")
            wrong = Path(td) / "other"
            wrong.write_text("other")
            common = dict(CARE_RESEARCH_PROFILE="nominal_plane_point_v1")
            on = dict(
                common,
                **dict.fromkeys(GROUND_FLAGS, "true"),
                **dict.fromkeys(GROUND_PATHS, str(f)),
            )
            verify_ground(on, True, f)
            for key in GROUND_FLAGS:
                with self.assertRaises(ValueError):
                    verify_ground(dict(on, **{key: "false"}), True, f)
            for key in GROUND_PATHS:
                with self.assertRaises(ValueError):
                    verify_ground(dict(on, **{key: str(wrong)}), True, f)
            off = dict(common, **dict.fromkeys(GROUND_FLAGS, "false"))
            verify_ground(off, False, f)
            with self.assertRaises(ValueError):
                verify_ground(dict(off, **{GROUND_PATHS[1]: str(f)}), False, f)

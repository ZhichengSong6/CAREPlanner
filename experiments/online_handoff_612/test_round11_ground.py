import hashlib
from pathlib import Path
import tempfile
import unittest

from round11_known_ground import ground_mode, patch_gate


class GroundEvidence(unittest.TestCase):
    def test_active_model_requires_matching_native_file_and_exact_authorized_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "surface.json"
            path.write_bytes(b"surface")
            alternate = Path(tmp) / "another.json"
            alternate.write_bytes(b"surface")
            env = dict(
                CARE_KNOWN_GROUND_ENABLED="true",
                CARE_ANALYTIC_GROUND_APPLY="true",
                CARE_ROUND11_GROUND_COMPARISON="true",
                CARE_KNOWN_GROUND_FILE=str(path),
                CARE_ANALYTIC_GROUND_FILE=str(path),
                CARE_ROUND11_GROUND_SHA256=hashlib.sha256(
                    path.read_bytes()
                ).hexdigest(),
            )
            self.assertTrue(ground_mode(env)["enabled"])
            for bad in (
                dict(CARE_KNOWN_GROUND_ENABLED="false"),
                dict(CARE_ANALYTIC_GROUND_FILE=str(alternate)),
                dict(CARE_ROUND11_GROUND_SHA256="0" * 64),
                dict(CARE_ROUND11_GROUND_COMPARISON="false"),
            ):
                with self.assertRaises(ValueError):
                    ground_mode(dict(env, **bad))

    def test_off_drops_ground_association_and_only_replaces_two_mode_assertions(self):
        self.assertEqual(
            ground_mode(
                dict(
                    CARE_KNOWN_GROUND_ENABLED="false",
                    CARE_ANALYTIC_GROUND_APPLY="false",
                )
            ),
            dict(enabled=False, source_sha256=None),
        )
        with self.assertRaises(ValueError):
            ground_mode(
                dict(
                    CARE_KNOWN_GROUND_ENABLED="false",
                    CARE_ANALYTIC_GROUND_APPLY="false",
                    CARE_ANALYTIC_GROUND_FILE="previous.json",
                )
            )
        before = (
            "    assert os.environ['CARE_SENSOR_ONLY'] == 'true'\n"
            "    assert os.environ['CARE_KNOWN_GROUND_ENABLED'] == 'false'\n"
            "    assert os.environ['CARE_ANALYTIC_GROUND_APPLY'] == 'false'\n"
            "    check_occupied_and_initial_body_prior()\n"
            "    log(known_ground=False, environment_source='unchanged_link_ToF_rays')\n"
            "    preserve_message_header_and_forward(real_rays)\n"
        )
        after = patch_gate(before)
        for untouched in (
            before.splitlines()[0],
            before.splitlines()[3],
            before.splitlines()[-1],
        ):
            self.assertIn(untouched, after)

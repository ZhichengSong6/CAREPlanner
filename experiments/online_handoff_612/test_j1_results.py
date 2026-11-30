from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from j1_results import enrollments, release, stopped_at
from run_round8_regression import save


class PhysicalRelease(unittest.TestCase):
    def test_pre_candidate_certification_and_audit_failures_keep_ros_order(self):
        row = dict(
            native_outcomes=[
                dict(
                    event="certification", path_id="first", reason="direct", ros_ns=10
                ),
                dict(event="certification", reason="snapshot_unavailable", ros_ns=30),
            ],
            candidate_review_and_profiles=dict(
                reviews=[
                    dict(committed="1", received_ros_ns=15, failure_kind="none"),
                    dict(
                        committed="0", received_ros_ns=20, failure_kind="handoff_missed"
                    ),
                ]
            ),
        )
        self.assertEqual(stopped_at(row), "handoff_missed / snapshot_unavailable")

    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.results = self.root / "j1"
        for arm, count in (("i3a", 12), ("i3b", 3), ("i3c", 3)):
            for repeat in range(count):
                tag = arm + str(repeat)
                self.row = dict(tag=tag, valid=True, armed=True, archive_sha256="abc")
                self.case = self.results / arm / "attempts" / f"{repeat}.json"
                save(self.case, [self.row])
                self.clean = (
                    self.root / ".runtime_tmp" / tag / "supervisor.cleanup.json"
                )
                save(self.clean, {"remaining": []})
                self.contact = self.results / "contacts" / tag / "window.json"
                save(
                    self.contact,
                    dict(
                        whole_window_source_verified=True,
                        expected_ticks=101,
                        missing_ticks=0,
                        moving_robot_contact_frames=int(tag == "i3c2"),
                    ),
                )

    def test_contact_as_outcome_retained_after_all_windows_and_cleanup(self):
        r = release(self.root, self.results)
        self.assertEqual(r["physics_ticks"], 18 * 101)
        self.assertEqual(r["moving_arm_contact_frames"], 1)
        self.assertTrue((self.results / "physical_release.json").is_file())

    def test_still_owned_process_and_journal_gap_prevent_release(self):
        save(self.clean, {"remaining": [1]})
        with self.assertRaisesRegex(ValueError, "Cleanup incomplete"):
            enrollments(self.root, self.results)
        save(self.clean, {"remaining": []})
        save(self.contact, dict(whole_window_source_verified=True, missing_ticks=1))
        with self.assertRaisesRegex(ValueError, "Incomplete world"):
            enrollments(self.root, self.results)

    def test_ambiguous_enrollment_has_no_denominator(self):
        save(self.case, [self.row, self.row])
        with self.assertRaisesRegex(ValueError, "one complete recording"):
            enrollments(self.root, self.results)

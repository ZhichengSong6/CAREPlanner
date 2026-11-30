"""Real transport callbacks, recorded raw trajectory, controlled simulation and host clocks."""
import copy
import io
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
import test_phase_e_candidate_admission as callbacks
from candidate_admission import payload_sha256, read_candidate_lease, transfer_message
from request_invariant import Successors, tokens


def wire_bytes(msg):
    buf = io.BytesIO()
    msg.serialize(buf)
    return buf.getvalue()


class SourceLeaseTests(unittest.TestCase):
    def fixture(self, enabled=True):
        env = patch.dict(os.environ, CARE_SIM_CLOCK_DEADLINES='true' if enabled else 'false')
        env.start()
        self.addCleanup(env.stop)
        fixture = callbacks.AdmissionTests('test_recorded_candidate_waits_for_both_gates')
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        return fixture

    def run_delayed(self, rtf, sim_delay):
        f = self.fixture()
        start = f.now
        f.g._candidate_cb(copy.deepcopy(f.raw))
        msg = f.g.transfer_pub.messages[0]
        reference, source, end = read_candidate_lease(msg)
        self.assertEqual(reference, '')
        self.assertEqual(source, callbacks.rospy.Time.from_sec(start).to_nsec())
        self.assertNotEqual(source, msg.trajectory.header.stamp.to_nsec())
        f.now += sim_delay
        f.wall += sim_delay / rtf
        f.transfer()
        offered = f.n.admission_status_pub.messages[0]
        item = f.n._admission_entries[(msg.session, msg.sequence)]
        self.assertEqual(item['lease_deadline_ros_ns'], end)
        f.ack()
        f.transfer()
        self.assertEqual(f.n._admission_receive_count, 1)
        f.gcdf()
        current = Successors()
        # The status may beat the transfer in the independent C2 subscriber.
        current.admission(tokens(offered.data))
        current.transfer(source + int(sim_delay*1e9), msg.action, msg.session,
                         msg.sequence, msg.trajectory.header.stamp.to_nsec(),
                         msg.remaining_budget_s, deadline_ns=end)
        self.assertTrue(current.reviewing(end-1))
        self.assertFalse(current.reviewing(end))
        f.now = start + .76
        f.wall += (.76 - sim_delay) / rtf
        # The verdict arrives before the cancellation notice, after the real cap.
        f.vbc()
        f.n._admission_tick()
        f.pump()
        result = (end-source, item['stage'], len(f.n.committed_pub.messages))
        self.doCleanups()
        return result

    def test_same_deadline_under_rtf_and_transport_delay(self):
        expected = (750000000, 'expired', 0)
        for rtf, delay in ((1., .20), (.5, .20), (.5, .10), (2., .30)):
            with self.subTest(rtf=rtf, delay=delay):
                self.assertEqual(self.run_delayed(rtf, delay), expected)

    def test_stale_initial_offer_never_dispatches(self):
        f = self.fixture()
        f.g._candidate_cb(copy.deepcopy(f.raw))
        f.now += .76
        msg = f.transfer()
        self.assertEqual(f.n._admission_entries[(msg.session, msg.sequence)]['stage'], 'expired')
        self.assertFalse(f.n.final_gcdf_query_pub.messages or f.n.committed_pub.messages)

    def test_retransmits_bind_context_and_tampering_is_rejected(self):
        f = self.fixture()
        original = '{"schema":1, "revision":9}'
        offer = f.g.sender.forward(f.raw, f.now, original)[0][1]
        duplicate = f.g.sender._message('offer', f.now+.02)
        self.assertEqual(offer.planned_prefix_context, duplicate.planned_prefix_context)
        self.assertEqual(offer.payload_sha256, duplicate.payload_sha256)
        self.assertEqual(read_candidate_lease(offer)[0], original)
        terminal = f.g.sender._message('preaudit_expired', f.now+.8)
        self.assertEqual(terminal.planned_prefix_context, original)
        self.assertEqual(terminal.payload_sha256, payload_sha256(f.raw, original))
        packet = json.loads(offer.planned_prefix_context)
        packet['deadline_ros_ns'] += 1_000_000_000
        offer.planned_prefix_context = json.dumps(packet)
        f.n._transfer_cb(offer)
        self.assertIn('reason=offer_payload_digest_mismatch', f.n.admission_status_pub.messages[-1].data)

    def test_receiver_stage_cap_counts_source_queue_time(self):
        f = self.fixture()
        f.n.final_gcdf_timeout_s = .12
        f.n.verification_timeout_s = .13
        f.g._candidate_cb(copy.deepcopy(f.raw))
        f.now += .26
        msg = f.transfer()
        entry = f.n._admission_entries[(msg.session, msg.sequence)]
        self.assertEqual(entry['lease_deadline_ros_ns']-entry['lease_issued_ros_ns'], 250000000)
        self.assertEqual(entry['stage'], 'expired')

    def test_safe_early_verdict_still_commits_normal_motion(self):
        f = self.fixture()
        f.start()
        f.certify()
        self.assertEqual(len(f.n.committed_pub.messages), 1)
        self.assertEqual(f.g.sender.completed_count, 1)

    def test_expiry_during_final_callback_prevents_signing(self):
        f = self.fixture()
        f.start()
        f.gcdf()
        source = f.now
        actual = f.n._measured_mismatch_inf_locked
        def slow_final_check(*args):
            before = actual(*args)
            f.now = source + .76
            return before
        with patch.object(f.n, '_measured_mismatch_inf_locked', side_effect=slow_final_check):
            f.vbc()
        self.assertFalse(f.n.committed_pub.messages)
        self.assertEqual(f.n._admission_expiry_count, 1)
        self.assertIn('safety_gate=candidate_lease', f.n.verification_event_pub.messages[-1].data)

    def test_disabled_wire_exact_and_mixed_old_sender_rejected(self):
        f = self.fixture(False)
        f.g._candidate_cb(copy.deepcopy(f.raw))
        offer = f.g.transfer_pub.messages[0]
        original = transfer_message('offer', offer.session, offer.sequence, offer.receiver_boot_id,
                                    f.raw, payload_sha256(f.raw), .75, '')
        self.assertEqual(wire_bytes(original), wire_bytes(offer))
        with patch.dict(os.environ, CARE_SIM_CLOCK_DEADLINES='true'):
            f.n._transfer_cb(offer)
            self.assertIn('reason=offer_sim_lease_invalid', f.n.admission_status_pub.messages[-1].data)

    def test_sim_offer_cannot_enter_legacy_receiver(self):
        f = self.fixture()
        f.g._candidate_cb(copy.deepcopy(f.raw))
        with patch.dict(os.environ, CARE_SIM_CLOCK_DEADLINES='false'):
            msg = f.transfer()
            self.assertEqual(f.n._admission_entries[(msg.session, msg.sequence)]['stage'], 'rejected')
            self.assertFalse(f.n.final_gcdf_query_pub.messages)


if __name__ == '__main__':
    unittest.main()

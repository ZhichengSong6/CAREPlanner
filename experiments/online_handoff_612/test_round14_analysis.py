import unittest
import numpy as np
from round14_bootstrap import packed
from audit_mount_envelope import replay
from round14_hold_ledger import classify,LABELS
from c1_install_probe import instrument,original
from pathlib import Path


class Round14(unittest.TestCase):
    def test_bitset_identity_including_last_cell(self):
        rng=np.random.default_rng(624);a=rng.random(replay.N)<.05;a[-1]=True
        b=packed(a);np.testing.assert_array_equal(np.unpackbits(b.view(np.uint8),bitorder='little')[:replay.N],a)
        self.assertEqual(len(b),(replay.N+63)//64)

    def test_passive_instrumentation_strips_exactly(self):
        base=Path(__file__).resolve().parents[2]/'src/egocentric_arm_planner'
        source=(base/'src/local_sparse_scp_planner.cpp').read_text();hdr=(base/'include/egocentric_arm_planner/local_sparse_scp_planner.hpp').read_text()
        after,_=instrument(source,hdr);self.assertEqual(original(after),source)

    def test_ledger_precedence_and_no_invented_route_failure(self):
        tick=dict(reason='native_plan_17',cause='solving',held='True')
        self.assertEqual(classify(tick,0.,{'running':'1'},None)[0],LABELS[6])
        tick.update(cause='other',reason='')
        self.assertEqual(classify(tick,0.,None,None)[0],LABELS[11])
        tick.update(cause='monitor_braking')
        self.assertEqual(classify(tick,0.,{'goal_stop_sample_ros_ns':'42'},None)[0],LABELS[0])
        self.assertEqual(classify(tick,0.,{},None)[0],LABELS[1])

    def test_tracking_lag_is_not_called_slow_reference(self):
        tick=dict(reason='',cause='',held='False')
        self.assertEqual(classify(tick,.2,None,None),(LABELS[2],'executing_tracking_lag_reference_gt_0.01rad_s'))
        self.assertEqual(classify(tick,None,None,None)[0],LABELS[11])
        self.assertEqual(classify(tick,.001,None,None)[0],LABELS[2])


if __name__=='__main__':unittest.main()

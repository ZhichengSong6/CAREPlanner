"""Fail-closed enrollment behavior; this is not physical S2 qualification."""
import os,sys,tempfile,threading,unittest
from collections import deque
from pathlib import Path
from round24_common import TMP,WORKTREE
sys.path.insert(0,str(WORKTREE/'src/egocentric_arm_planner/scripts'))
from tb2_inline_monitor import InlineMonitor
from shared_stop_latch import create,SharedStopLatch
import tb2_epoch

class Enrollment(unittest.TestCase):
    def test_missing_input_holds_before_enrollment_and_latches_after(self):
        with tempfile.TemporaryDirectory(dir=TMP,prefix='inline_unit_') as d:
            root=Path(d);path=root/'stop.latch';arm=root/'authority.json'
            keys=['CARE_STOP_LATCH_FILE','CARE_TB1_ARM_FILE','CARE_TB2_LOCAL_RECOVERY','CARE_COMMAND_AUDIT_LOG']
            old={k:os.environ.get(k) for k in keys}
            os.environ.update(CARE_STOP_LATCH_FILE=str(path),CARE_TB1_ARM_FILE=str(arm),CARE_TB2_LOCAL_RECOVERY='false',CARE_COMMAND_AUDIT_LOG='false')
            create(path);latch=SharedStopLatch(str(path),force=True)
            m=InlineMonitor.__new__(InlineMonitor);m.enabled=True;m.lock=threading.Lock();m.states=deque();m.maps=deque();m.history=deque();m.sequence=0;m.lease_ns=11_000_000;m.sha='unit';m.audit=root;m.certificate=Path(str(path)+'.tb2_certificate.json')
            try:
                with latch.guard() as stop:
                    self.assertFalse(m.propose(stop,100_000_000,[0.]*7));self.assertFalse(stop.latched)
                    arm.write_text('{}')
                    self.assertFalse(m.propose(stop,110_000_000,[0.]*7));self.assertTrue(stop.latched)
                    self.assertEqual(stop.words[24],0)
            finally:
                latch.close()
                for k,v in old.items():
                    if v is None:os.environ.pop(k,None)
                    else:os.environ[k]=v

class LatestReceipt(unittest.TestCase):
    def test_equal_stamp_new_unknown_map_is_checked(self):
        import numpy as np
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory(dir=TMP,prefix='latest_map_unit_')as d:
            root=Path(d);path=root/'stop.latch';arm=root/'authority.json';arm.write_text('{}')
            old=dict(os.environ);os.environ.update(CARE_STOP_LATCH_FILE=str(path),CARE_TB1_ARM_FILE=str(arm),CARE_TB2_LOCAL_RECOVERY='false',CARE_COMMAND_AUDIT_LOG='false')
            create(path);latch=SharedStopLatch(str(path),force=True)
            monitor=InlineMonitor.__new__(InlineMonitor);monitor.enabled=True;monitor.input_audit=False;monitor.lock=threading.Lock();monitor.sequence=0;monitor.lease_ns=11_000_000;monitor.sha='unit';monitor.audit=root;monitor.certificate=Path(str(path)+'.tb2_certificate.json')
            monitor.states=deque([(100,np.zeros(7),np.zeros(7)),(100,np.ones(7),np.zeros(7))]);monitor.maps=deque([(100,np.array([1],np.uint8)),(100,np.array([0],np.uint8))]);monitor.history=deque([(0,np.zeros(7))]);seen=[]
            def evaluate(q,dq,stamp,now,times,commands,n,pending,wire,size,result):
                seen.append((q.copy(),wire.copy()));result[:]=[.004 if wire[0]==0 else .005,100,2];return 0
            monitor.library=SimpleNamespace(tb2_measured_clearance=evaluate)
            try:
                with latch.guard()as stop:self.assertFalse(monitor.propose(stop,101,[0.]*7));self.assertTrue(stop.latched)
                np.testing.assert_array_equal(seen[0][0],np.ones(7));self.assertEqual(seen[0][1].tolist(),[0])
            finally:latch.close();os.environ.clear();os.environ.update(old)

class HistorySuffix(unittest.TestCase):
    def test_trim_is_bitwise_identical_for_every_valid_state_age(self):
        import numpy as np
        from tb2_inline_monitor import causal_suffix
        sys.path.append(str(WORKTREE/'experiments/viscdf_round23'))
        from tb1_motion import Motion
        motion=Motion();times=np.arange(0,401_000_000,10_000_000,dtype=np.int64);commands=np.sin(np.arange(len(times))[:,None]+np.arange(7)[None])*0.1;history=list(zip(times,commands));short=causal_suffix(history,300_000_000)
        for age in range(51):
            args=(np.zeros(7),np.zeros(7),400_000_000-age*1_000_000,400_000_000)
            full=motion.predict(*args,times,commands,latency_ns=21_000_000)
            trimmed=motion.predict(*args,[r[0]for r in short],[r[1]for r in short],latency_ns=21_000_000)
            for key in ('q','command','times_ns'):np.testing.assert_array_equal(full[key],trimmed[key])

if __name__=='__main__':unittest.main()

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

if __name__=='__main__':unittest.main()

"""A valid new owner cannot erase an old output or authorize a queued owner."""
import copy,json,os,sys,tempfile,unittest
from pathlib import Path
from round24_common import TMP,WORKTREE
sys.path.insert(0,str(WORKTREE/'src/egocentric_arm_planner/scripts'))
import tb2_epoch as E
from shared_stop_latch import create,SharedStopLatch
from tb2_recovery_proof import completed,inspect,EvidenceError

class RecoveryEvidence(unittest.TestCase):
    def test_new_owner_and_retired_outputs_are_distinguished(self):
        with tempfile.TemporaryDirectory(dir=TMP,prefix='recovery_proof_unit_')as d:
            root=Path(d);path=root/'stop.latch';old_env=dict(os.environ)
            os.environ.update(CARE_TB2_LOCAL_RECOVERY='true',CARE_STOP_LATCH_FILE=str(path),CARE_GLOBAL_STOP_FILE=str(root/'unit_global'),CARE_TB2_M_SHA256='unit_M')
            create(path);E.initialize(path);latch=SharedStopLatch(str(path),force=True)
            try:
                with latch.guard()as stop:
                    stop.trip_if_below(.004,.005,100_000_000,10);before=list(stop.words)
                    ready=dict(safe=True,physical_rest=True,e_M_sha256='unit_M',latch_mono_ns=before[5],decision_ns=200_000_000,state_age_ns=0,physical_rest_dwell_ns=60_000_000,physics_checked_ns=200_000_000,prediction_m=.005)
                    self.assertTrue(E.recover(stop,250_000_000,220_000_000,201_000_000,ready))
                rec=completed(root,'unit_M');self.assertEqual(len(rec),1);after=rec[0]['mono'];epoch=rec[0]['epoch']
                (Path(str(path)+'.authorized_commits')/'owner_250000000.json').write_text(json.dumps(dict(epoch=epoch,execution_stamp_ns=250_000_000,serialized_sha256s=['wire'])))
                def row(stage,kind,owner,begin,end):return dict(stage=stage,kind=kind,owner=owner,begin=begin,end=end,sim=250_000_000)
                negative=row(9,4,10,before[4]-1,before[5]+1)
                new=row(2,1,250_000_000,after+10,after+11)
                self.assertTrue(inspect([negative,new],rec,root)['passed'])
                old=row(7,1,10,after+12,after+13)
                proof=inspect([negative,new,old],rec,root);self.assertFalse(proof['passed']);self.assertEqual(proof['violations'][0]['reason'],'retired_owner_after_recovery')
                early=row(3,1,10,before[5]+2,before[5]+3)
                self.assertFalse(inspect([negative,early,new],rec,root)['passed'])
                self.assertFalse(inspect([negative,new],[],root)['passed'])
                damaged=copy.deepcopy(rec[0]['source']);damaged['rest_certificate']['safe']=False
                Path(str(path)+'.recoveries.jsonl').write_text(json.dumps(damaged)+'\n')
                with self.assertRaises(EvidenceError):completed(root,'unit_M')
            finally:
                latch.close();os.environ.clear();os.environ.update(old_env)

if __name__=='__main__':unittest.main()

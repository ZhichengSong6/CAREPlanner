"""Isolated safety protocol checks; not a substitute for the stock-chain bench."""
import json,os,struct,sys,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace as NS
from round24_common import TMP,WORKTREE
sys.path.insert(0,str(WORKTREE/'src/egocentric_arm_planner/scripts'))
from shared_stop_latch import SharedStopLatch,create,NOMINAL
import tb2_epoch as E

class RecoveryProtocol(unittest.TestCase):
    def test_recovery_never_clears_global_or_continuation_stop(self):
        with tempfile.TemporaryDirectory(prefix='epoch_unit_',dir=TMP) as root:
            path=Path(root)/'stop.latch';global_file=Path(root)/'unit_only_global.json'
            os.environ.update(CARE_TB2_LOCAL_RECOVERY='true',CARE_STOP_LATCH_FILE=str(path),CARE_GLOBAL_STOP_FILE=str(global_file),CARE_TB2_M_SHA256='unit_model')
            create(path);E.initialize(path);initial=E.epoch();latch=SharedStopLatch(str(path),force=True)
            try:
                with latch.guard() as stop:
                    stop.trip_if_below(0.,.005,100_000_000,7)
                    ready=dict(safe=True,physical_rest=True,e_M_sha256='unit_model',latch_mono_ns=stop.words[5],decision_ns=200_000_000,state_age_ns=1_000_000,physical_rest_dwell_ns=50_000_000,physics_checked_ns=200_000_000,prediction_m=.005)
                    self.assertFalse(E.recover(stop,201_000_000,99_000_000,200_000_000,ready))
                    self.assertFalse(E.recover(stop,201_000_000,150_000_000,200_000_000,{}))
                    self.assertFalse(E.recover(stop,201_000_000,150_000_000,200_000_000,dict(ready,physical_rest=False)))
                    global_file.write_bytes(b'unit safety stop');original=global_file.read_bytes()
                    self.assertFalse(E.recover(stop,201_000_000,150_000_000,200_000_000,ready))
                    self.assertEqual(global_file.read_bytes(),original);global_file.unlink()
                    self.assertTrue(E.recover(stop,201_000_000,150_000_000,200_000_000,ready));self.assertFalse(stop.latched)
                    row=E.epoch();self.assertEqual(row[2],initial[2]+1);self.assertEqual(row[3],201_000_000)
                    def msg(g,owner):return NS(data=[0.]*7,layout=NS(dim=[NS(label='care_tb2_epoch_v1:{}:{}:1'.format(g,owner))]))
                    self.assertFalse(E.command_authorized(msg(initial[2],250_000_000),row))
                    self.assertFalse(E.command_authorized(msg(row[2],100_000_000),row))
                    self.assertFalse(E.command_authorized(msg(row[2],250_000_000),row))
                    owner_file=Path(str(path)+'.authorized_commits')/'owner_250000000.json'
                    owner_file.write_text(json.dumps(dict(epoch=row[2],execution_stamp_ns=250_000_000,serialized_sha256s=['unit_wire_hash'])))
                    self.assertTrue(E.command_authorized(msg(row[2],250_000_000),row))
                    cert=struct.unpack('<8Q7d',Path(str(path)+'.tb2_certificate.json.bin').read_bytes())
                    self.assertEqual(cert[5],row[2]);self.assertEqual(cert[4],211_000_000)
                    stop.trip_if_below(0.,.005,300_000_000,8);stop.record(2,NOMINAL,300_000_000)
                    ready.update(latch_mono_ns=stop.words[5],decision_ns=400_000_000,physics_checked_ns=400_000_000)
                    self.assertFalse(E.recover(stop,401_000_000,350_000_000,400_000_000,ready));self.assertEqual(stop.words[24],1)
            finally:latch.close()
            rows=[json.loads(l) for l in Path(str(path)+'.recoveries.jsonl').read_text().splitlines()]
            self.assertEqual(sum(r.get('completed')is True for r in rows),1)
            self.assertEqual(rows[0]['before_latch'][2],1)

if __name__=='__main__':unittest.main()

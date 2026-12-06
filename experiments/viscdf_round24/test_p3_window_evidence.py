"""Episode and censoring semantics, not a physical safety qualification."""
import copy,json,shutil,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import p3_window_evidence as evidence
from round24_common import TMP,sha
from command_proof import WIRE

class Episodes(unittest.TestCase):
    def test_repeated_negative_callbacks_one_episode_and_unrecovered_censor(self):
        with tempfile.TemporaryDirectory(dir=TMP,prefix='p3_episode_unit_')as d:
            root=Path(d);folder=root/'window';(root/'TB2').mkdir();(folder/'brake_audit').mkdir(parents=True);(folder/'command_audit').mkdir()
            for role in('M','S'):(root/'TB2'/('e_'+role+'.json')).write_text(json.dumps(dict(unit=role)))
            controls={'CARE_BRAKE_AWARE_MONITOR':'true','CARE_BRAKE_AWARE_SIGNOFF':'false'}
            controls.update({'CARE_TB2_'+role+'_SHA256':sha(root/'TB2'/('e_'+role+'.json'))for role in('M','S')})
            rows=[]
            for mono,sim,stage,kind,velocity in[(90,90_000_000,9,4,0),(110,110_000_000,9,4,0),(120,120_000_000,9,4,0),(220,220_000_000,2,1,0),(230,230_000_000,2,1,.01),(310,310_000_000,9,4,0),(320,320_000_000,9,4,0)]:
                row=np.zeros((),WIRE);row['begin']=mono;row['end']=mono+1;row['sim']=sim;row['stage']=stage;row['kind']=kind;row['v'][0]=velocity;rows.append(row)
            np.asarray(rows,WIRE).tofile(str(folder/'command_audit/commands_test.bin'))
            (folder/'candidate_vbc_summary.csv').write_text('%time,field.data\n110000000,total_eval_ms=1.25\n')
            result=dict(stack='F+M',clock=dict(arm_clock_ns=100_000_000),raw_run_directory=str(folder),producer_proof=dict(passed=True))
            recoveries=[dict(mono=100),dict(mono=200)]
            with patch.object(evidence,'OUT',root),patch.object(evidence,'completed',return_value=recoveries):evidence.apply(folder,result,controls)
            self.assertEqual(result['monitor_brakes'],2)
            self.assertEqual([r['callbacks']for r in result['TB2_stop_episodes']],[2,2])
            self.assertEqual(result['monitor_recovered_episodes'],1);self.assertEqual(result['monitor_unrecovered_episodes'],1)
            self.assertAlmostEqual(result['monitor_mean_recovery_s'],.12)
            self.assertTrue(all(v is None for v in result['brake_categories'].values()))
            replay=root/'retained_replay';shutil.copytree(folder,replay)
            reconstructed=copy.deepcopy(result);reconstructed['raw_run_directory']=str(replay)
            with patch.object(evidence,'OUT',root),patch.object(evidence,'completed',return_value=recoveries):evidence.apply(replay,reconstructed,controls)
            self.assertEqual(result['TB2_brake_raw_causes_sha256'],reconstructed['TB2_brake_raw_causes_sha256'])

if __name__=='__main__':unittest.main()

import io,json,os,tempfile,unittest
from pathlib import Path
from zipfile import ZipFile
from unittest.mock import patch
from replacement_trace import records

class DiagnosticWindowBoundary(unittest.TestCase):
 def fixture(self,folder,stamps):
  clock=folder/'clock_pairs.csv';clock.write_text('clock_ns,monotonic_ns\n2000000000,4000000000\n4000000000,6000000000\n6000000000,8000000000\n8000000000,10000000000\n')
  (folder/'task_clock.json').write_text(json.dumps(dict(arm_clock_ns=2000000000,target_sim_duration_s=5.)))
  data=io.BytesIO()
  with ZipFile(data,'w') as z:
   for kind in ('trigger','request','grant'):
    text='%time,field.data\n'
    if kind=='trigger':text+=''.join(str(t)+',reason=test\n' for t in stamps)
    z.writestr('run/candidate_replacement_'+kind+'.csv',text)
  data.seek(0)
  env=dict(CARE_DIAGNOSTIC_UNHANDLED_REPLACEMENT_INPUTS='true',CARE_DIAGNOSTIC_CLOCK_PAIRS_FILE=str(clock),
   CARE_ROUND18_CENSOR_OUTSIDE_TASK_DIAGNOSTICS='true',CARE_ROUND18_OUTSIDE_TASK_DIAGNOSTICS_FILE=str(folder/'excluded.json'))
  return data,env
 def test_only_outside_task_receipts_are_censored(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);data,env=self.fixture(p,[1000000000,3000000000,9000000000])
   with patch.dict(os.environ,env),ZipFile(data) as z:r=records(z)
   self.assertEqual([x['ros_s'] for x in r],[3.]);self.assertEqual(len(json.loads((p/'excluded.json').read_text())['excluded']),2)
 def test_missing_in_window_clock_still_fails(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);data,env=self.fixture(p,[2500000000]);(p/'clock_pairs.csv').write_text('clock_ns,monotonic_ns\n3000000000,4000000000\n8000000000,10000000000\n')
   with patch.dict(os.environ,env),ZipFile(data) as z,self.assertRaises(ValueError):records(z)

if __name__=='__main__':unittest.main()

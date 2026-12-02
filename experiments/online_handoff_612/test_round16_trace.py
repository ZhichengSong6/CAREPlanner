import csv,io,os,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile
from replacement_trace import records

class MissingReceiver(unittest.TestCase):
 def make(self,request=''):
  data=io.BytesIO()
  with ZipFile(data,'w') as z:
   for kind,body in [('trigger','%time,field.data\n150,version=1 reason=repair_qp_failure\n'),('request',request),('grant','')]:z.writestr('run/candidate_replacement_'+kind+'.csv',body)
  data.seek(0);return ZipFile(data)
 def test_missing_receiver_is_never_fabricated_as_a_grant(self):
  with self.make() as z,patch.dict(os.environ,{},clear=True):
   with self.assertRaises(ValueError):records(z)
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp)/'clock.csv';p.write_text('clock_ns,monotonic_ns\n100,1000\n200,1200\n')
   with patch.dict(os.environ,{'CARE_DIAGNOSTIC_UNHANDLED_REPLACEMENT_INPUTS':'true','CARE_DIAGNOSTIC_CLOCK_PAIRS_FILE':str(p)}):
    with self.make() as z:
     r=records(z);self.assertEqual(r[0]['event'],'unhandled_native_trigger');self.assertTrue(r[0]['runtime_receipt_missing']);self.assertAlmostEqual(r[0]['monotonic_s'],1100/1e9)
    with self.make('%time,field.data\n155,request_id=1\n') as z:
     with self.assertRaises(ValueError):records(z)

if __name__=='__main__':unittest.main()

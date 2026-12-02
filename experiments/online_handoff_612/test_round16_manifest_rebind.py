import unittest,tempfile
from pathlib import Path
from round16_manifest_rebind import rebind
from run_round8_regression import digest,save,load

class Rebind(unittest.TestCase):
 def test_only_identical_deleted_path_can_move(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);rt=root/'private';rt.mkdir();p=rt/'Arm.urdf';p.write_bytes(b'registered');f=root/'deployment.json'
   row=dict(path='outputs/r1_unknown_full_20261117/baseline/fixed/runtime/Arm.urdf',sha256=digest(p));save(f,dict(runtime=str(rt),entry_files=[row]))
   self.assertEqual(len(rebind(root,f)),1);self.assertEqual(load(f)['entry_files'][0]['sha256'],row['sha256'])
   save(f,dict(runtime=str(rt),entry_files=[row]));p.write_bytes(b'different')
   with self.assertRaises(ValueError):rebind(root,f)

if __name__=='__main__':unittest.main()

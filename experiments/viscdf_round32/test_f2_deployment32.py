"""Namespaced receipts cannot borrow qualification from a different build."""
import copy,json,tempfile,unittest
from pathlib import Path
from common31 import OUT,save
from gate31 import scientific_smokes
class Deployment(unittest.TestCase):
    def test_old_receipt_default_and_new_hash_binding(self):
        # Actual previous-round F1 receipt shape, never issued as live R32 proof.
        legacy=OUT.parent/'viscdf_round31/F1/deployment_qualified.json'
        old=json.loads(legacy.read_text())
        self.assertEqual(len(old['rows']),16)
        with tempfile.TemporaryDirectory()as temp:
            root=Path(temp)
            for variant in ('F1','F2_1','F2_1r1'):
                proof=copy.deepcopy(old);proof['native_manifest_sha256']=variant
                save(root/variant/'deployment_qualified.json',proof)
                for r in proof['rows']:
                    src=legacy.parent/'SMOKE'/(str(r['index'])+'.json')
                    row=json.loads(src.read_text());row['native_manifest_sha256']=variant
                    save(root/variant/'SMOKE'/src.name,row)
            self.assertTrue(scientific_smokes({},dict(native_manifest_sha256='F1'),root))
            self.assertTrue(scientific_smokes(dict(incremental_variant='F2_1'),dict(native_manifest_sha256='F2_1'),root))
            self.assertTrue(scientific_smokes(dict(incremental_variant='F2_1r1'),dict(native_manifest_sha256='F2_1r1'),root))
            self.assertFalse(scientific_smokes(dict(incremental_variant='F2_1'),dict(native_manifest_sha256='F1'),root))
            path=root/'F2_1/SMOKE/3.json';row=json.loads(path.read_text());row['native_manifest_sha256']='F1';save(path,row)
            self.assertFalse(scientific_smokes(dict(incremental_variant='F2_1'),dict(native_manifest_sha256='F2_1'),root))
    def test_missing_and_unregistered(self):
        with tempfile.TemporaryDirectory()as temp:
            root=Path(temp)
            self.assertFalse(scientific_smokes(dict(incremental_variant='F2_1'),dict(native_manifest_sha256='x'),root))
            self.assertFalse(scientific_smokes(dict(incremental_variant='../F0L'),dict(native_manifest_sha256='x'),root))
if __name__=='__main__':unittest.main()

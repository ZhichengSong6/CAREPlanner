import tempfile,unittest
from pathlib import Path
from round18_protocol import old_log_plan

class ProtectedCleanup(unittest.TestCase):
 def test_current_raw_and_symlink_are_not_selected(self):
    with tempfile.TemporaryDirectory() as d:
        root=Path(d);base=root/'logs/c5_5_vbc_gcdf_regime';base.mkdir(parents=True)
        old=base/'case_20260901';old.mkdir();now=base/'c627gf014e1';now.mkdir();link=base/'case_20261001';link.symlink_to(now,target_is_directory=True)
        f=root/'sizes';f.write_text('10\tlogs/c5_5_vbc_gcdf_regime/case_20260901\n100\tlogs/c5_5_vbc_gcdf_regime/c627gf014e1\n100\tlogs/c5_5_vbc_gcdf_regime/case_20261001\n')
        plan=old_log_plan(root,f,target_free=10)
        self.assertEqual([r['path'] for r in plan['items']],[str(old)])
        self.assertTrue(now.exists());self.assertTrue(link.is_symlink())

if __name__=='__main__':unittest.main()

"""Deletion-policy negative tests, actual path independence and old receipts."""
import json
import tempfile
import unittest
from pathlib import Path
from disk32 import Policy,deps_paths,DIAGNOSTICS
from common32 import ROOT,WORKTREE,OUT


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.p=Policy(self.root,{}, {}, {'c641formal':31,'c635old':25,'c636keep':26})
    def tearDown(self):self.tmp.cleanup()
    def file(self,path):
        p=self.root/path;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b'evidence');return p
    def test_v4_wins_rejected_candidate(self):
        p=self.file('DEVB/candidates/00_000/bytes.bin')
        self.p.explicit[str(p)]='v4';self.assertIsNone(self.p.category(p))
    def test_live_build_wins_raw(self):
        p=self.file('c641formal/build/bytes.bin');self.p.prefixes[p.parent]='active build'
        self.assertIsNone(self.p.category(p))
    def test_all_six_diagnostics_protected(self):
        for tag in DIAGNOSTICS:
            p=self.file(tag+'/bytes.bin');self.assertIsNone(self.p.category(p))
    def test_resolved_named_capture(self):
        p=self.file('c637etp010e1retry1/bytes.bag')
        self.assertEqual(self.p.category(p),'4_resolved_old_capture_raw')
    def test_unknown_older_or_round26_not_authorized(self):
        self.assertIsNone(self.p.category(self.file('c636keep/bytes.bin')))
        self.assertIsNone(self.p.category(self.file('unknown/bytes.bin')))
    def test_model_and_report_retained(self):
        for name in ['summary.bin','weights.pt','result.npz','outcome.json','checkpoint.bin']:
            self.assertIsNone(self.p.category(self.file('c641formal/'+name)))
    def test_current_raw_and_old_raw(self):
        self.assertEqual(self.p.category(self.file('c641formal/bytes.bin')),'6_round30_31_nondiagnostic_raw')
        self.assertEqual(self.p.category(self.file('c635old/bytes.bin')),'5_old_window_raw')
    def test_symlink_external_and_protected_alias(self):
        target=self.file('source/bytes.bin');alias=self.root/'c641formal/bytes.bin';alias.parent.mkdir()
        alias.symlink_to(target);self.assertIsNone(self.p.category(alias))
        self.p.explicit[str(target)]='protected';self.assertEqual(self.p.protected(alias),'protected')
        other=self.root/'external';other.symlink_to('/etc/passwd');self.assertIsNone(self.p.category(other))
    def test_git_and_source_prefix(self):
        self.assertIsNone(self.p.category(self.file('.git/objects/bytes.bin')))
    def test_core_and_audit(self):
        self.assertIsNone(self.p.category(self.file('c641formal/paper_windows/bytes.zip')))
        self.assertIsNone(self.p.category(self.file('c641formal/decision_audit/bytes.bin')))
        self.assertIsNone(self.p.category(self.file('c641formal/smoke_retention/core.zip')))
        self.assertIsNone(self.p.category(self.file('c641formal/smoke_retention/native_upload_delta.zip')))
        self.assertIsNone(self.p.category(self.file('c641formal/old_directory/window_core.zip')))
    def test_static_model_bytes_are_not_raw_capture(self):
        for folder in ('src','devel','scripts'):
            p=self.file('c641formal/baseline/fixed/runtime/'+folder+'/normalization.bin')
            self.assertIsNone(self.p.category(p))
    def test_historical_receipt_formats(self):
        self.assertEqual(deps_paths({'protected_paths':['/a','/b']}),['/a','/b'])
        self.assertEqual(deps_paths({'files':[{'file':'/c','sha256':'old'}]}),['/c'])
        with self.assertRaises(ValueError):deps_paths({'files':[{}]})
        for rn,name in [(28,'whitelist_extension.json'),(29,'whitelist_append29.json')]:
            from common32 import STUDY
            self.assertGreater(len(deps_paths(json.loads((STUDY/('viscdf_round'+str(rn))/'DEPS'/name).read_text()))),10)
    def test_actual_root_and_worktree_authority(self):
        self.assertEqual(ROOT,Path('/home/zhicheng/Project/CAREPlanner'))
        self.assertEqual(OUT.name,'viscdf_round32')
        self.assertTrue(WORKTREE.is_absolute())
    def test_fast_ancestry_is_identical_to_path_parents(self):
        from common32 import under
        values=['.','a','a/b','a/bc','a/../b','..','/','/a','/abc','/a/b','/a/../b']
        for a in values:
            for b in values:
                x,y=Path(a),Path(b)
                self.assertEqual(under(x,y),x==y or y in x.parents,(a,b))
    def test_inventory_fast_path_matches_fresh_policy(self):
        for name in ['c641formal/bytes.bin','DEVB/candidates/00_000/bytes.npz','c637etp010e1/bytes.bag']:
            p=self.file(name);resolved=p.parent.resolve()/p.name
            self.assertEqual(self.p.protected(p),self.p.protected(p,resolved))
            if self.p.protected(p) is None:
                self.assertEqual(self.p.category(p),self.p._category_unprotected_regular(p))


if __name__=='__main__':unittest.main()

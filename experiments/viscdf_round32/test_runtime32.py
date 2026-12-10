"""Namespace, quota and historical-receipt regressions; never starts Gazebo."""
import json
import unittest
from pathlib import Path
from unittest.mock import patch
import common32
import paths_config31 as paths
import register_windows as registration
from gate31 import conditions


class RuntimeTests(unittest.TestCase):
    def test_paths_share_one_authority_and_do_not_alias_parent(self):
        self.assertEqual(paths.ROOT, common32.ROOT)
        self.assertEqual(paths.OUT, common32.OUT)
        self.assertNotEqual(paths.OUT, common32.R31)
        self.assertEqual(paths.CONFIG_FILE.name, 'paths32.json')

    def test_historical_safety_fields_preserved(self):
        old=json.loads((paths.R22/'windows/preregistration.json').read_text())['rows'][9]
        plan=dict(case='002',scene='baseline',repeat=1,group='ref002',
                  report_group='REF',report_stack='F0L',rehearsal=False)
        current=registration.row_from(plan,0)
        changed=set(plan)|{'index','round','series','stage','kind','stack',
            'model_payload_audit','window_sim_s','seed','runtime_build_dir','native_record'}
        self.assertEqual({k:v for k,v in old.items() if k not in changed},
                         {k:v for k,v in current.items() if k not in changed})
        self.assertEqual(current['round'],32)
        self.assertEqual(current['native_record'],'native_F0L_scope2.json')

    def test_only_development_and_old_pairings_enrollable(self):
        with self.assertRaises(RuntimeError):registration.registration_file('TEST')
        with self.assertRaises(AssertionError):registration.scene_plan(
            dict(split='test',index=6),'F0L','x','REF')
        self.assertEqual(registration.DEV_IDS,[4,6,16,17,19,20,25,26,36,39])

    def test_quota_and_safety_boundaries(self):
        flags=dict(rehearsal='R-CLEAN',p0=False,smokes=True,static=True,
            paper=True,auxiliary=True,contact=False,line_stop=False,pending=0,
            formal=184,nonformal=29,disk_good=True,bytes_used=86e9,test=False)
        self.assertEqual(conditions(**flags),[])
        for key,value,reason in [('formal',185,'quota exhausted'),
                ('nonformal',30,'quota exhausted'),('contact',True,'contact stop'),
                ('bytes_used',86e9+1,'14GB reserve unavailable'),
                ('test',True,'test windows forbidden'),
                ('disk_good',False,'disk monitor not current')]:
            self.assertIn(reason,conditions(**dict(flags,**{key:value})))
        self.assertIn('P0 qualification missing',conditions(**dict(flags,rehearsal=False)))

    def test_legacy_launch_receipt_classifier_imports(self):
        from launch_evidence import counts
        self.assertTrue(callable(counts))
        from disk32 import deps_paths
        self.assertEqual(deps_paths({'protected_paths':['/a']}),['/a'])
        self.assertEqual(deps_paths({'files':[{'file':'/b','sha256':'old'}]}),['/b'])


if __name__=='__main__':unittest.main()

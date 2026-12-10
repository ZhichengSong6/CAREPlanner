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

    def test_real_validation_order_never_calls_dedup_or_seeds_smokes(self):
        import tempfile
        import validate32 as v
        calls=[]
        with tempfile.TemporaryDirectory() as directory:
            base=Path(directory)
            for name in ['DK/paper_rechecks/after/completed.json','AUX/qualified.json',
                         'PREFLT/latest_static.json','AUX/paper36.json']:
                p=base/name;p.parent.mkdir(parents=True,exist_ok=True)
                p.write_text('{"qualified":true}')
            with patch.object(v,'OUT',base), \
                 patch.object(v,'command',side_effect=lambda *x:calls.append(x)), \
                 patch.object(v,'environment',return_value={}), \
                 patch.object(v.subprocess,'run') as runner, \
                 patch.object(v,'rehearse',side_effect=lambda x:calls.append(('rehearse',x))) as close:
                v.run()
                runner.assert_not_called()
                close.assert_called_once_with(1)
        smokes=[c[1] for c in calls if c[0]=='smoke29.py']
        self.assertEqual(smokes,list(range(16)))
        static=next(i for i,c in enumerate(calls) if c[0]=='rehearse')
        self.assertTrue(all(i<static for i,c in enumerate(calls) if c[0]=='smoke29.py'))
        self.assertFalse(any('dedup' in str(c) for c in calls))

    def test_only_exact_waiting_validator_ancestor_exempt_not_siblings(self):
        import host_monitor as h
        base=Path(h.__file__).parent
        rows=[dict(pid=100,ppid=90,state='S',cmdline='/usr/bin/python3 -u '+str(base/'run_task29.py')+' CLEAN 0 --attempt 1'),
              dict(pid=90,ppid=80,state='S',cmdline='/usr/bin/python3 -u '+str(base/'validate32.py')),
              dict(pid=200,ppid=90,state='R',cmdline='/usr/bin/python3 other.py')]
        reviewed={'validate32.py':h.sha(base/'validate32.py')}
        self.assertEqual(h.owned_schedulers(rows,100,reviewed),{90})
        self.assertNotIn(200,h.owned_schedulers(rows,100,reviewed))
        for replacement in ['REF 0','CLEAN 1']:
            bad=[dict(r) for r in rows]
            bad[0]['cmdline']=bad[0]['cmdline'].replace('CLEAN 0',replacement)
            self.assertEqual(h.owned_schedulers(bad,100,reviewed),set())
        for replacement in ['R','T']:
            bad=[dict(r) for r in rows];bad[1]['state']=replacement
            self.assertEqual(h.owned_schedulers(bad,100,reviewed),set())
        self.assertEqual(h.owned_schedulers(rows,100,{'validate32.py':'changed'}),set())
        retry=[dict(r) for r in rows]
        retry[0]['cmdline']=retry[0]['cmdline'].replace('--attempt 1','--attempt 2')
        retry[1]['cmdline']+=' --rehearsal-attempt 2'
        self.assertEqual(h.owned_schedulers(retry,100,reviewed),{90})
        retry[1]['cmdline']=retry[1]['cmdline'].replace('attempt 2','attempt 3')
        self.assertEqual(h.owned_schedulers(retry,100,reviewed),set())


if __name__=='__main__':unittest.main()

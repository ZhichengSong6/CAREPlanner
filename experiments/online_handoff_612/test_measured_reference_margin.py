import json
import sys
import tempfile
import unittest
from pathlib import Path

from brake_start_trials import MODEL
from calibrate_tracking_envelope import sha
from fit_measured_reference_envelope import make_table
from freeze_i5_split import verify_prospective_collection
from round9_physical_sources import W
sys.path.insert(0,str(W/'src/egocentric_arm_planner/scripts'))
from measured_reference_margin import MeasuredReferenceMargin
from unified_margin import JOINTS,LINKS,UnsupportedSpeed


class PairedLookup(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.file=Path(self.tmp.name)/'model.json'
        g1=dict(joint_names=list(JOINTS),urdf_sha256=sha(W/MODEL),links={l:dict(lever_m=[1.,0,0,0,0,0,0],max_calibrated_speed_mps=.025) for l in LINKS})
        self.summary={}
        for l in LINKS:
            for i,j,e,s in [(0,0,.001,.001),(0,2,.003,.009),(1,1,.002,.006),(2,1,.001,.002),(2,2,.001,.001)]:
                obs=lambda m:dict(maximum=m,samples=1,trials=1)
                self.summary[f'{l}/{i}/{j}']=dict(e=obs(e),s=obs(s),tau_s=.02)
        self.model=make_table(g1,self.summary)

    def load(self):
        self.file.write_text(json.dumps(self.model));return MeasuredReferenceMargin.load(self.file,W/MODEL,JOINTS)

    def test_missing_pairs_and_partial_last_bin_are_refused(self):
        x=self.load();self.assertAlmostEqual(x.at_speed('link1',.025,.025).s_m,.0108)
        for vm,vf in ((.02501,.025),(.02,0.),(-.01,0.),(0.,float('nan'))):
            with self.assertRaises(UnsupportedSpeed):x.at_speed('link1',vm,vf)

    def test_axis_swap_and_monotone_closure_are_observable(self):
        x=self.load();z=[0.]*7;q=[.02]+[0.]*6
        self.assertAlmostEqual(x.at('link1',z,q).r_m,.0194)
        with self.assertRaises(UnsupportedSpeed):x.at('link1',q,z)
        self.assertEqual(x.at_speed('link1',.02,.005),x.at_speed('link1',.005,.005))

    def test_negative_or_unsupported_claims_are_rejected(self):
        self.model['links']['link4']['cells'][2][2]['e_m']=0.
        with self.assertRaises(ValueError):self.load()

    def test_real_physics_cannot_start_on_a_postexposure_or_changed_model(self):
        folder=Path(self.tmp.name);cohort='prospective_planned_hold';(folder/cohort/'trials').mkdir(parents=True)
        names={'model_sha256':'measured_reference_envelope.json','split_sha256':'split.json','prospective_design_sha256':cohort+'/design.json'}
        for filename in names.values():(folder/filename).write_text('{}')
        ids={k:sha(folder/p) for k,p in names.items()};(folder/'freeze.json').write_text(json.dumps({'inputs':ids}))
        trial=folder/cohort/'trials/0001.json';trial.write_text('{}')
        with self.assertRaises(ValueError):verify_prospective_collection(folder,cohort)
        trial.unlink();verify_prospective_collection(folder,cohort)
        (folder/'split.json').write_text('{"changed":true}')
        with self.assertRaises(ValueError):verify_prospective_collection(folder,cohort)


if __name__=='__main__':unittest.main()

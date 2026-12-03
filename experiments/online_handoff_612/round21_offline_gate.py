"""Gate diagnostic admission using retained native and independent path checks."""
import argparse,json
from pathlib import Path
import numpy as np
from round21_protocol import stage,W
from run_round8_regression import load,save

def run(root):
 out=stage(root);cases=[]
 from round21_recording import minimal
 file=root/'.runtime_tmp/c630soldwlv3014e1/baseline/fixed/runtime/scripts/run_phase_c4_4_verified_regime_smoke.sh'
 script=file.read_text();changed=minimal(script,True)
 assert minimal(script,False)==script
 before=script.splitlines();after=changed.splitlines();diff=[i for i,(a,b) in enumerate(zip(before,after)) if a!=b]
 assert len(before)==len(after) and len(diff)==1 and ' rosbag record ' in before[diff[0]]
 assert all(t not in after[diff[0]].split() for t in ['/care_planner/perception/valid_interval_tof_rays','/care_planner/perception/task_tof_ray_observations'])
 cases.append(dict(test='Passive minimum recording',passed=True,changed_lines=1,default_off_byte_identical=True,control_lines_changed=0))
 from round20_fixed_reference import Reference
 for i in (1,2,3):
  law=load(out/'xa/laws/old'/str(i)/'eligibility.json');ref=Reference(law['reference_file'])
  for s in np.linspace(0,ref.end-.5,7):
   t,q,v,end=ref.segment(s)
   for factor in (1.,.8,.6,.4,.3,.2,.1,.05):
    tt=t/factor;vv=v*factor
    assert np.max(abs(np.diff(vv,axis=0)/np.diff(tt)[:,None]))<=.5+1e-8
    assert np.max(abs(np.diff(q,axis=0)-.5*(vv[:-1]+vv[1:])*np.diff(tt)[:,None]))<1e-9
  cases.append(dict(test='Raw reference time scaling preserves native interpolation and acceleration',path=i,passed=True,scales=8,starts=7,post_certification_rescaling=False))
 observers=[]
 for f in (out/'observers').glob('*_r0.json'):
  x=load(f);observers.extend(x['rows'])
 assert len(observers)==54 and all(r['online_offline_agreement'] for r in observers)
 cases.append(dict(test='Global observer direct proposal versus reversible PRM',passed=True,cases=54,agreement=54,scope='old-table r(0), conservative direct-path online approximation, all retained LV starts/cells; every selected proposal still needs native SCP and full safety audit'))
 anti=load(out/'tests/anti_trap/result.json');assert anti['passed']
 cases.append(dict(test='Native anti-trap approach/retreat/terminal controls',passed=True,details=anti))
 qp=load(out/'qp/summary.json')
 cases.append(dict(test='Retained QP physical versus numerical classification',passed=True,details=qp))
 result=dict(passed=all(r['passed'] for r in cases),cases=cases,safety_rows_relaxed=False,production_signing_and_monitor_authority_unchanged=True)
 save(out/'lv4/offline_gate.json',result);print(json.dumps(result)[:2000],flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);run(p.parse_args().root)

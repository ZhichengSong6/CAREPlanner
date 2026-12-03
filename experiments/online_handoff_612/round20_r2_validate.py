"""Read-only R2 holdout assessment; never uses its evidence to refit."""
import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import round19_features as native
from round20_protocol import stage
from round20_r2 import check
from round20_rt import joint_parts
from run_round8_regression import load,save,digest

def job(item):
 native.stage=stage
 return native.measure(item)

def run(root,cohort='independent',workers=2):
 out=stage(root)/'r2';model=load(out/'brake_start_envelope.json');freeze=load(out/'freeze.json');pre=load(out/cohort/'pre_exposure.json')
 if digest(out/'brake_start_envelope.json')!=freeze['sha256'] or pre['frozen_sha256']!=freeze['sha256']:raise ValueError('R2 holdout table changed')
 d=load(out/cohort/'design.json');files=sorted((out/cohort/'trials').glob('*.json'))
 if len(files)!=len(d['rows']):raise ValueError('Incomplete preregistered fresh cohort')
 with ProcessPoolExecutor(workers) as pool:
  rows=[]
  for n,f in enumerate(pool.map(job,[(root,'R20_R2_'+cohort,out/cohort,p) for p in files])):
   target=d['rows'][f['index']];errors,domain=check(model,f);adv=bool(target.get('adversarial_validation'))
   v=f.get('actual_trigger_speed_mps',{}).get(target['target_link']);lower=target['target_bin_lower_mps'];upper=target['target_bin_upper_mps']
   near=any(c['link']==target['target_link'] and c['bin']<=1 for c in f.get('role_cells',[])) if adv else False
   row=dict(index=f['index'],adversarial=adv,errors=errors,domain=domain,valid=f.get('valid'),
    upper20=bool(not adv and v is not None and lower+.8*(upper-lower)<=v<=upper),near_zero_source_present=near,
    target_link=target['target_link'],trigger_speed_mps=v,physical_rest_confirmed=f.get('physical_stop',{}).get('physical_rest_confirmed',False))
   row['passed']=bool(not errors and not domain and row['physical_rest_confirmed'] and (near if adv else True));rows.append(row)
   if n%25==0:print('R2 fresh assessment',n+1,'/',len(files),flush=True)
 from brake_start_envelope import PHYSICS
 contact=0;frames=0
 for folder in (out/cohort/'sessions').iterdir():
  file=folder/'physics.bin'
  if not file.exists():continue
  size=file.stat().st_size//PHYSICS.itemsize;a=np.memmap(file,mode='r',dtype=PHYSICS,shape=(size,));contact+=int(np.count_nonzero(a['contacts']));frames+=size
 proxy=[]
 for l,t in model['links'].items():
  for i,v in enumerate(model['speed_upper_mps']):
   if t['s_m'][i] is None:continue
   bound=joint_parts(t['lever_m'],min(v,t['max_calibrated_speed_mps']),model['guard']['latency_s'])['sum_m']
   proxy.append(dict(link=l,node=v,proxy_m=bound,s_m=t['s_m'][i],passed=t['s_m'][i]+1e-12>=bound))
 back=load(out/'retrospective.json');passed=sum(r['passed'] for r in rows);upper=sum(r['upper20'] for r in rows);ad=sum(r['adversarial'] and r['passed'] for r in rows)
 result=dict(cohort=cohort,table_sha256=freeze['sha256'],trials=len(rows),passed_trials=passed,failed_trials=len(rows)-passed,upper20_trials=upper,adversarial_trials=sum(r['adversarial'] for r in rows),adversarial_passed=ad,
  coverage_rad=pre['pose_coverage'],contacts=contact,physics_frames=frames,rows=rows,proxy=proxy,
  retrospective_passed=back['passed']==back['trials'] and not back['online_failures'],
  passed=passed==len(rows) and upper>=len(rows)/2 and ad==sum(r['adversarial'] for r in rows) and not contact and all(x['passed'] for x in proxy) and back['passed']==back['trials'] and not back['online_failures'],
  user_decision='R2 report only, no mainline replacement',validation_used_for_fit=False)
 save(out/cohort/'assessment.json',result);print('R2 VALIDATION',passed,'/300 upper20',upper,'adversaries',ad,'contacts',contact,'passed',result['passed'],flush=True);return result

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);p.add_argument('--cohort',default='independent');p.add_argument('--workers',type=int,default=2);a=p.parse_args();run(a.workspace,a.cohort,a.workers)

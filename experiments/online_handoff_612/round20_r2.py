"""R2 construction with approved saturated joint-box proxy, no holdout fitting."""
import argparse,copy,os
from pathlib import Path
import numpy as np
from round20_protocol import stage,W,R1_SHA
from round20_rt import joint_parts
from round18_s0 import current_table
from run_round8_regression import STUDY,load,save,immutable,digest

def features(root):
 yield from (root/STUDY/'612_round19/r1/features').glob('*/*.json')
 yield from (stage(root)/'r1/features/R20_adversarial').glob('*.json')

def check(model,f):
 errors=[];domain=[]
 if not f.get('valid'):return [dict(kind='invalid',error=f.get('error'))],[]
 for kind,key in [('e','tracking_cells'),('s','physical_phase_cells'),('role','role_cells')]:
  for c in f[key]:
   if kind=='e' and f.get('pool')=='SV_fast':continue  # Different controller; stopping and combined I1 bounds still checked.
   tab=model['links'][c['link']];b=c['bin'];limit=tab['e_m'][b] if kind=='e' else tab['s_m'][b]
   if kind=='role' and not c['source'].startswith('measured_header/'):limit=None if limit is None else limit+tab['e_m'][b]
   value=c['proved_material_upper_m'] if kind=='role' else c['upper_m']
   if limit is None or value>limit+1e-10:errors.append(dict(kind=kind,link=c['link'],bin=b,value_m=value,allowed_m=limit,source=c.get('source')))
 for l,roles in f['role_maxima'].items():
  for role,v in roles.items():
   if v>model['links'][l]['max_calibrated_speed_mps']:domain.append(dict(link=l,role=role,speed=v,cap=model['links'][l]['max_calibrated_speed_mps']))
 return errors,domain

def run(root):
 out=stage(root)/'r2';out.mkdir(exist_ok=True)
 if (out/'freeze.json').exists():return load(out/'brake_start_envelope.json')
 rt=load(stage(root)/'rt/decomposition.json');ad=load(stage(root)/'rt/adversarial/assessment.json')
 rho=max(rt['rho_max_observed_lower']['ratio'],ad['worst_ratio_to_joint_box']['ratio_to_raw_joint_box'])
 if rho>1.5:
  save(out/'stop.json',dict(reason='raw bound omission requires investigation',rho_prime_max=rho));return
 k=max(1.,1.15*rho);r1=load(W/'src/care_confidence_map/config/brake_start_envelope_r1.json');_,old=current_table(root);model=copy.deepcopy(r1)
 paths=sorted(features(root));rows=[load(p) for p in paths];good=[f for f in rows if f.get('valid')]
 online=load(stage(root)/'r1/online_pool.json')['records']
 extra=load(stage(root)/'r1/extra_online_summary.json');online+=extra.get('records',extra.get('rows',[]))
 details=[]
 for l,tab in model['links'].items():
  a=np.zeros(len(model['speed_upper_mps']))
  for f in good:
   for c in f['physical_phase_cells']:
    if c['link']==l:a[c['bin']]=max(a[c['bin']],c['upper_m'])
   for c in f['role_cells']:
    if c['link']!=l:continue
    # Same-material enclosing bound, rather than claiming the finite sample
    # maximum is exact. Command-origin tracking e is accounted separately.
    allowance=0. if c['source'].startswith('measured_header/') else tab['e_m'][c['bin']]
    if allowance is not None:a[c['bin']]=max(a[c['bin']],c['proved_material_upper_m']-allowance)
  for c in online:
   if c.get('link')==l:a[c['bin']]=max(a[c['bin']],c['upper_m'])
  values=[]
  for b,v in enumerate(model['speed_upper_mps']):
   if tab['s_m'][b] is None:values.append(np.nan);continue
   box=joint_parts(tab['lever_m'],min(v,tab['max_calibrated_speed_mps']),model['guard']['latency_s'])['sum_m']
   floor=0.
   if v<=.02:
    j=int(np.searchsorted(old['speed_upper_mps'],v));floor=old['links'][l]['s_m'][j]+.0005
   values.append(max(k*box,1.2*a[b],floor))
   details.append(dict(link=l,node=v,k_box_m=k*box,empirical_upper_m=float(a[b]),empirical_with_factor_m=float(1.2*a[b]),near_zero_floor_m=floor,old_R1_s_m=tab['s_m'][b]))
  values=np.maximum.accumulate(values)
  tab['s_m']=[float(v) if np.isfinite(v) else None for v in values]
  tab['r_m']=[None if v is None else .005+e+v for e,v in zip(tab['e_m'],tab['s_m'])]
  tab['stopping_source']='R20 authorized saturated joint-box proxy or1.2 same-material retrospective upper, monotone upper-bin; no historical multiplier'
 model.update(version='round20_R2_joint_box_v1',R2_k=k,rho_prime_max=rho,historical_multiplier_applied=False,
  proxy_definition='Full joint box with |qdot|<=2rad/s and .5rad/s2 delay acceleration and braking; user confirmed. Old scalar proxy reported only.',
  mainline_replacement_authorized=False,parent_R1_sha256=R1_SHA)
 save(out/'construction.json',dict(k=k,rho_prime_max=rho,valid_historical_and_adversarial_trials=len(good),invalid_trials=len(rows)-len(good),online_components=len(online),nodes=details))
 save(out/'brake_start_envelope.json',model)
 immutable(out/'freeze.json',dict(sha256=digest(out/'brake_start_envelope.json'),validation_exposures=0,
  fit_feature_hashes={str(p):digest(p) for p in paths},R1_sha256=R1_SHA,user_proxy_decision='Saturated full joint box (b)+(c); old scalar reference differences retained',R2_replace_authorized=False))
 errors=[]
 for f in good:
  e,domain=check(model,f)
  if e:errors.append(dict(pool=f['pool'],index=f['index'],errors=e,domain=domain))
 online_fail=[]
 for c in online:
  allowed=model['links'][c['link']]['s_m'][c['bin']]
  if allowed is None or c['upper_m']>allowed+1e-10:online_fail.append(c)
 save(out/'retrospective.json',dict(trials=len(good),passed=len(good)-len(errors),failures=errors,online_components=len(online),online_failures=online_fail,
  online_domain_scope='Some past certified stops exceeded current advertised domain; bounds checked when their retrospective bin is supported, unsupported evidence listed, never counted as legal extrapolation',
  scope='Old trials plus all R1 validation and new70 adversarial; unchanged e separately checked; finite-sample enclosures, not statistical population certification'))
 print('R2 frozen',k,digest(out/'brake_start_envelope.json'),'retrospective failures',len(errors),'online',len(online_fail),flush=True)
 return model

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);run(p.parse_args().workspace)

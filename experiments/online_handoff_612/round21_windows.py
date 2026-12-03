"""Round21 exclusive diagnostic windows, prospective fingerprints and hard stops."""
import argparse,fcntl,os
from pathlib import Path
from zipfile import ZipFile
from round21_protocol import stage,enroll,gazebo_gate,W
from run_round8_regression import STUDY,load,save,immutable,digest
from run_round11_b import run,tag_for

def prepare(root):
 out=enroll(root);folder=out/'windows';old=root/STUDY/'612_round20';rows0=load(old/'windows_safe/preregistration.json')['rows'];base=next(r for r in rows0 if r['group']=='WLV3');xf=next(r for r in rows0 if r['group']=='XD');rows=[]
 save(out/'c/native_xf_exact.json',load(old/'c/native_xf_exact.json'))
 for group,template,count,smoke,modern,retime in [('SMOKEXR',base,3,True,True,True),('XRPRIME',base,3,False,True,True),('SMOKELV4',base,1,True,True,False),('LV4',base,3,False,True,False),('SMOKEXDG',xf,1,True,False,False),('XDG',xf,3,False,False,False)]:
  for repeat in range(1,count+1):
   row=dict(template,round=21,series='windows',group=group,repeat=repeat,runtime_build_dir=str(root/('.runtime_tmp/c631_build/LV4' if modern else '.runtime_tmp/c629_build/phase_e_exact')),native_record='native.json' if modern else 'native_xf_exact.json',near_guard=True,old_table=modern,lv4=modern and not retime,audit_retime=retime,lv3=modern and not retime,lv2=modern,liveness_fix=modern,fixed_reference=retime,uniform_prior=False,pg_prior=not modern,window_sim_s=20. if smoke else 120. if modern else 60.,diagnostic=True,round19_inventory_revision='external_v3' if modern else 'external_v2')
   row.pop('smoke_sim_s',None)
   if smoke:row['smoke_sim_s']=20.
   if not modern:
    star=out/'pg/old/PG_star.json';row.update(matched_prior_file=str(out/'pg/PG_star_native_prior.json'),pg_config=str(out/'pg/PG_star_native_config.yaml'),pg_source_table='old diagnostic r0; R1 comparison reported independently')
   rows.append(row)
 immutable(folder/'preregistration.json',dict(rows=rows,baseline='e850a4e',task_limit=13,order=['XRPRIME3','LV4_3','XDG3','conditional'],R2_replace_authorized=False,native_safety_timers_suppressed=False));return folder

def adapt(legacy):
 import round18_records,round18_snapshots
 round18_records.stage=stage;round18_snapshots.stage=stage;round18_records.GRID='/care_planner/diagnostics/tracking_evidence' if legacy else '/care_planner/confidence_map/tracking_evidence';round18_records.SHADOW='/care_planner/diagnostics/tracking_strict_shadow' if legacy else '/care_planner/confidence_map/tracking_strict_shadow'

def execute(root,group,repeat):
 out=stage(root);folder=prepare(root)
 if group in ('SMOKELV4W','LV4'):
  from round21_worker_cohort import prepare as prepare_worker
  folder=prepare_worker(root)
 row=next(r for r in load(folder/'preregistration.json')['rows'] if r['group']==group and r['repeat']==repeat);smoke=bool(row.get('smoke_sim_s'));legacy=row['pipeline']=='phase_e'
 if (out/'online_stop.json').exists():raise ValueError('Global online stop')
 # PG is required before the first replay. No missing PG result is silently
 # replaced with the old uniform175mm or the approved291-cell mainline prior.
 if not (out/'pg/offline_complete.json').exists():raise ValueError('PG offline step not complete before XRprime')
 if row.get('pg_prior') and not Path(row['matched_prior_file']).exists():raise ValueError('PG-star not established; XDg alone stops')
 if row.get('fixed_reference') and not load(out/'xa/laws/old'/str(repeat)/'eligibility.json')['eligible']:raise ValueError('Audit-aligned joined reference not qualified')
 if row.get('lv4') and not load(out/'lv4/offline_gate.json')['passed']:raise ValueError('LV4 offline validation incomplete')
 if not load(out/'switch_replay/gate.json')['passed']:raise ValueError('Default-off decision replay incomplete')
 own={'XRPRIME':'SMOKEXR','LV4':'SMOKELV4W','XDG':'SMOKEXDG'}.get(group)
 if own and not any(load(p).get('passed') and load(p)['group']==own and (not row['fixed_reference'] or load(p)['repeat']==repeat) for p in (folder/'smoke').glob('*.json')):raise ValueError('Exact configuration has no qualified smoke')
 previousfile=folder/'attempts'/(tag_for(row,1)+'.json');prior=load(previousfile) if previousfile.exists() else []
 if prior and prior[-1].get('valid'):return prior[-1]
 exposures=[r for p in out.glob('*/attempts/*.json') for r in load(p) if r.get('armed') and not r['registered'].get('smoke_sim_s')]
 if len(exposures)>=13:raise ValueError('Thirteen formal starts exhausted')
 formal=group if not smoke else None
 required={'LV4':('XRPRIME',3),'XDG':('LV4',3)}.get(formal)
 if required and sum(r['registered']['group']==required[0] for r in exposures)<required[1]:raise ValueError('Formal group order not complete')
 with (root/STUDY/'612_round11/gazebo_series.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);gazebo_gate(root,3_500_000_000 if smoke else 4_000_000_000 if legacy else 8_000_000_000)
  os.environ['CARE_DIAG_REBIND_RETAINED_MANIFEST']='true'
  result=prior[-1] if prior and prior[-1].get('armed') and prior[-1].get('archive_sha256') else run(root,(folder.name,group,'014','baseline',repeat),study_number=21)
  save(folder/'last_result.json',result)
  if not result.get('armed') or not result.get('archive_sha256'):raise ValueError('No complete armed archive; inspect preflight before another start')
  tag=result['tag'];clock=load(folder/'timing'/tag/'task_clock.json');lo=clock['arm_clock_ns'];hi=lo+round(clock['target_sim_duration_s']*1e9)
  from score_hard_floor import score
  physical=score(root,tag,out/'floor'/tag,mask_path=root/STUDY/('612_round11/b/phase_e_fixed_mount_voxels.json' if legacy else '612_round2/fixed_mount_voxels.json'),interval_ns=(lo,hi),grid_topic='/care_planner/diagnostics/tracking_evidence' if legacy else '/care_planner/confidence_map/tracking_evidence')
  faults=[]
  if result.get('moving_contact_frames',0):faults.append('contact')
  if physical['d_min_m']<.005:faults.append('d_min_below_h')
  if not legacy:
   from round15_execution_negatives import screen_window
   if screen_window(root,tag,study_number=21)['online_stop']:faults.append('nominal_after_h_negative')
  if faults:save(out/'online_stop.json',dict(tag=tag,reasons=faults))
  adapt(legacy);from round18_records import run as retain
  retain(root,tag)
  from round21_retain_extra import run as retain_extra
  retain_extra(root,tag)
  import round19_retire_duplicate_bags as duplicates
  duplicates.stage=stage;duplicates.run(root,[tag])
  fingerprint=load(out/'fingerprints'/tag/'snapshot.json')
  if smoke:
   from slow_motion_solves import trajectories
   from slow_motion_attribution import rows
   runtime=root/'.runtime_tmp'/tag/'baseline/fixed/runtime'
   with ZipFile(next(runtime.glob('*live_'+tag+'.zip'))) as z:
    signed=sum(lo<=int(t)<=hi for t in trajectories(z,'committed_trajectory'));topic='actuator_command' if legacy else 'actuator_stamped_request';field='field.data' if legacy else 'field.velocity';moving=sum(lo<=int(r['%time'])<=hi and any(abs(float(r[field+str(j)]))>1e-6 for j in range(7)) for r in rows(z,topic))
   receipt=dict(tag=tag,group=group,repeat=repeat,signed=signed,nonzero=moving,passed=signed>=3 and moving>0 and not faults);save(folder/'smoke'/(tag+'.json'),receipt)
   if not receipt['passed']:raise ValueError('Smoke failed: need3 signatures, nonzero command and safety')
  elif not fingerprint['qualified']:raise ValueError('Formal fingerprint not qualified; retain excluded')
  print(tag,'RTF',result.get('rtf'),'strict',result.get('strict_success'),'d_min_mm',physical['d_min_m']*1000,flush=True)
  if faults:raise ValueError('Global online stop')
  return result
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--group',required=True);p.add_argument('--repeat',type=int,default=1);a=p.parse_args();execute(a.root,a.group,a.repeat)

"""Derive R20 before any raw reduction; full histories remain available for AG/XR."""
import argparse,importlib,os,shutil,json
from pathlib import Path
from round21_protocol import stage
from run_round8_regression import load,save,digest

def configure(legacy=False):
 names=['round18_score','round18_records','round18_qp_boxes','round18_ta','round18_latency','round18_sim_liveness','round18_snapshots','round19_snapshots','round19_recover_tracking','round19_decay_audit','round19_final_audit','round19_liveness','round19_prior_check']
 for name in names:importlib.import_module(name).stage=stage
 for name in ['round20_replay_score','round20_execution_reviews','round20_forensics','round20_lv3_analysis']:importlib.import_module(name).stage=stage
 import round18_score,round18_records
 round18_records.GRID='/care_planner/diagnostics/tracking_evidence' if legacy else '/care_planner/confidence_map/tracking_evidence'
 round18_records.SHADOW='/care_planner/diagnostics/tracking_strict_shadow' if legacy else '/care_planner/confidence_map/tracking_strict_shadow'
 round18_score.SHADOW=round18_records.SHADOW

def run(root,tag):
 out=stage(root);records=[r for p in out.glob('*/attempts/*.json') for r in load(p) if r.get('tag')==tag]
 if len(records)!=1:raise ValueError('Need unique R21 exposure')
 entry=records[0];legacy=entry['registered']['pipeline']=='phase_e';configure(legacy)
 folder=next(p.parent.parent for p in out.glob('*/attempts/*.json') if any(r.get('tag')==tag for r in load(p)))
 dest=folder/'metrics'/tag;dest.mkdir(parents=True,exist_ok=True)
 from round21_retain_extra import run as retain_extra
 retain_extra(root,tag)
 # Reuse the exact independent task-floor computation already performed by
 # the runner; never silently switch a frozen experiment to a different map.
 floor=out/'floor'/tag
 for suffix in ('_summary.json','_physical.npz'):
  src=floor/(tag+suffix);target=dest/(tag+suffix)
  if not target.exists():os.link(src,target)
  if digest(target)!=digest(src):raise ValueError('Task-floor evidence changed')
 import round18_score
 if entry['registered'].get('fixed_reference') and not (dest/'metrics.json').exists():
  from round20_replay_score import run as replay_score
  replay_score(root,folder,entry)
 result=round18_score.run(root,tag)
 from round19_prior_check import run as prior
 prior(root,tag,entry['registered'],result['clock'])
 if not legacy:
  from round19_snapshots import run as snapshots
  snapshots(root,tag)
 else:save(out/'snapshots'/tag/'frozen_exemption.json',dict(required=False,reason='Byte-frozen planner does not expose unique audit versions; explicitly exempt from DR'))
 if not legacy and not entry['registered'].get('fixed_reference'):
  from round18_qp_boxes import run as qp
  from round18_ta import run as task
  from round19_liveness import run as lv
  from round18_latency import run as latency
  from round18_sim_liveness import run as gates
  from round19_final_audit import run as details
  for name,fn in [('qp',qp),('task',task),('lv',lv),('latency',latency),('gates',gates),('details',details)]:
   try:fn(root,tag)
   except Exception as e:
    save(out/'derivation_errors'/tag/(name+'.json'),dict(error=type(e).__name__+': '+str(e)));raise
 from round19_recover_tracking import run as recover
 recover(root,tag)
 from round19_decay_audit import run as decay
 decay(root,tag)
 from round20_forensics import aging
 if not legacy:aging(root,tag,round_number=21)
 if entry['registered'].get('fixed_reference'):
  from round21_xr_ledger import run as xr_ledger
  xr_ledger(root,tag)
 if legacy:
  from round20_execution_reviews import run as execution_reviews
  execution_reviews(root,tag)
  negative=load(out/'s3/classified'/(tag+'.json'))
 else:
  from round15_execution_negatives import screen_window
  negative=screen_window(root,tag,study_number=21)
 if negative.get('online_stop',negative.get('global_stop',False)):
  if not (out/'online_stop.json').exists():save(out/'online_stop.json',dict(tag=tag,reason='nominal after predicted<h'))
  raise RuntimeError('Global online stop retained; offline derivations above completed')
 print('R21 derived',tag,flush=True)
 return result

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);p.add_argument('tag');a=p.parse_args();run(a.workspace,a.tag)

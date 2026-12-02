"""Read-only R19 derivation from retained, identity-bound native evidence."""
import argparse,json,re
from pathlib import Path
from collections import Counter,defaultdict
from zipfile import ZipFile
import numpy as np
from round19_protocol import stage
from run_round8_regression import load,save

def run(root,tag):
 o=stage(root);mf=next(o.glob('*/metrics/'+tag+'/metrics.json'));m=load(mf);lo=m['clock']['arm_clock_ns'];hi=lo+round(m['clock']['target_sim_duration_s']*1e9)
 events=[json.loads(l) for l in (o/'retained'/tag/'native_events.jsonl').open()];active=None;max_overlap=0;overlaps=[];calls=[];statuses=Counter();keys=Counter();denied=0;trans=[];timeouts=[]
 for e in events:
  text=e['text'];f=dict(x.split('=',1) for x in text.split() if '=' in x);at=int(f.get('ros_ns',e['header_ns']))
  if '[PLAN_PHASE]' in text and lo<=at<=hi:
   phase=f.get('phase')
   if phase=='scp_start':
    if active is not None:overlaps.append(dict(previous=active,current=f))
    active=f;max_overlap=max(max_overlap,1+bool(overlaps))
   elif phase=='scp_end':
    status=re.search(r' status=(.*?) solved=',text);status=status.group(1) if status else f.get('status','unknown');statuses[status]+=1
    if active is not None:
     calls.append(dict(plan=f['plan'],status=status,sim_s=(at-int(active['ros_ns']))/1e9,wall_s=(int(f['wall_ns'])-int(active['wall_ns']))/1e9));active=None
  if '[LV2_SOLVE_INPUT]' in text and lo<=at<=hi:
   if f.get('accepted')=='1':keys[f['key']]+=1
   else:denied+=1
  if '[c4_regime]' in text:
   match=re.search(r'\[c4_regime\] (\w+) -> (\w+) reason=(\S+)',text)
   if match:trans.append(dict(at=e['header_ns'],old=match[1],new=match[2],reason=match[3]))
  if '[LV2_REPAIR]' in text and lo<=at<=hi:timeouts.append(dict(at=at,seconds=float(f['no_progress_s'])))
 mode='NORMAL';last=lo;episodes=[]
 for t in trans:
  if t['at']<lo:mode=t['new'];continue
  if t['at']>hi:break
  if mode=='REPAIR':episodes.append(dict(start=last,end=t['at'],seconds=(t['at']-last)/1e9,exit=t['reason']))
  mode=t['new'];last=t['at']
 if mode=='REPAIR':episodes.append(dict(start=last,end=hi,seconds=(hi-last)/1e9,exit='window_end'))
 counts=Counter();errors=Counter();gains=0;after_arm=Counter()
 with ZipFile(o/'retained'/tag/'minimal_raw.zip') as z:
  names=[n for n in z.namelist() if n.endswith('_observation.jsonl')]
  for name in names:
   for line in z.open(name):
    e=json.loads(line)
    if not lo<=round(e.get('ros_s',0)*1e9)<=hi:continue
    counts[e['stage']]+=1
    if e['stage']=='generation_failed':errors[e['fields'].get('error','unknown')]+=1
    if e['stage']=='acquisition_published':gains+=len(e['fields'].get('point_gain_events',[]))
 versions=defaultdict(set)
 for line in (o/'snapshots'/tag/'float_map.versions.jsonl').open():
  e=json.loads(line);versions[e['snapshot_key']].add(e['sha256'])
 def stats(k):return dict(zip(['p50','p90','p99'],np.percentile([r[k] for r in calls],[50,90,99]).tolist())) if calls else None
 result=dict(tag=tag,qp_calls=len(calls),qp_statuses=dict(statuses),qp_call_sim_s=stats('sim_s'),qp_call_wall_s=stats('wall_s'),overlapping_starts=overlaps,exact_solve_key_records=sum(keys.values()),accepted_repeated_exact_keys={k:v for k,v in keys.items() if v>1},memo_duplicate_suppressions=denied,repair_episodes=episodes,maximum_repair_duration_s=max((e['seconds'] for e in episodes),default=0),repair_timeouts=timeouts,observation_stages=dict(counts),generation_errors=dict(errors),acquisition_gain_events=gains,unique_snapshot_keys=len(versions),ambiguous_full_float_keys=[k for k,v in versions.items() if len(v)!=1],scope='Exact native phases and transition logs; longest whole REPAIR duration is a conservative no-progress-duration check, not inferred from sampled mode summaries.')
 save(o/'lv2/detailed'/(tag+'.json'),result);print(tag,'QP',len(calls),'overlap',len(overlaps),'exact_repeat',len(result['accepted_repeated_exact_keys']),'max_REPAIR_s',result['maximum_repair_duration_s'],'errors',dict(errors),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('tags',nargs='+');a=p.parse_args()
 for t in a.tags:run(a.root,t)

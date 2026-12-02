import argparse,math,struct
from pathlib import Path
from collections import Counter
import numpy as np
from round19_protocol import stage
from round19_snapshots import backing,records,blob
from run_round8_regression import load,save

def run(root,tag):
 o=stage(root);prefix=o/'snapshots'/tag/'float_map';data,index=backing(prefix);bysha={r['sha256']:r for r in records(Path(index))};byversion={}
 for r in records(Path(str(prefix)+'.versions.jsonl')):
  v=int(r['snapshot_key'].rsplit(':',1)[1]);byversion[v]=r['sha256']
 mf=next(o.glob('*/metrics/'+tag+'/metrics.json'));m=load(mf);lo=m['clock']['arm_clock_ns'];hi=lo+round(m['clock']['target_sim_duration_s']*1e9)
 with np.load(o/'cache'/(tag+'_grids.npz')) as z:t=z['stamps'];s=z['states'];v=z['source_versions']
 dtype=np.dtype(dict(names=['bootstrap','test','last'],formats=['<f4','<f4','<f8'],offsets=[16,20,32],itemsize=135));causes=Counter();events=[];seen=set();decays=[]
 for i in np.flatnonzero((t>=lo)&(t<=hi)):
  if i==0:continue
  ids=np.flatnonzero((s[i-1]==1)&(s[i]==0))
  if not len(ids):continue
  sha=byversion[int(v[i])];r=bysha[sha];raw=blob(data,r['offset'],sha);decay=struct.unpack_from('<d',raw,48)[0];threshold=decay*math.log(2.)-.1;decays.append(decay);a=np.frombuffer(raw,dtype=dtype,offset=57,count=len(s[i]));age=t[i]/1e9-a['last'][ids]
  for cell,elapsed in zip(ids,age):
   reason='native_evidence_age_expired' if elapsed>=threshold else 'source_stamp_in_future' if elapsed<0 else 'evidence_removed_or_prior_transition';causes[reason]+=1;seen.add(int(cell));events.append(dict(cell=int(cell),relative_s=(int(t[i])-lo)/1e9,age_s=float(elapsed),native_last_free_age_s=threshold,reason=reason,source_version=int(v[i])))
 result=dict(tag=tag,FREE_to_UNKNOWN_events=len(events),unique_cells=len(seen),causes=dict(causes),native_temporal_decay_time_s=sorted(set(decays)),first_relative_s=min((e['relative_s'] for e in events),default=None),last_relative_s=max((e['relative_s'] for e in events),default=None),events=events,scope='Only exact native tracking wires previously SHA-verified from retained full-float source versions; no nearest snapshot substitution. Threshold is the unchanged native100s decay*ln2 minus0.1s reader-age reserve.')
 save(o/'decay'/(tag+'.json'),result);print(tag,len(events),dict(causes),result['first_relative_s'],flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('tags',nargs='+');a=p.parse_args()
 for t in a.tags:run(a.root,t)

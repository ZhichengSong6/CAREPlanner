"""Recheck every recorded global-observer query against its exact state map."""
import argparse,hashlib,json
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from round21_protocol import stage
from round21_views import Search
from run_round8_regression import load,save

def run(root,tag):
 out=stage(root);search=Search(root)
 with np.load(out/'cache'/(tag+'_grids.npz')) as z:stamps=z['stamps'].copy();states=z['states'].copy();versions=z['source_versions'].copy()
 with ZipFile(out/'retained'/tag/'minimal_raw.zip') as z:
  rows=[json.loads(l) for n in z.namelist() if n.endswith('_observation.jsonl') for l in z.open(n)]
 m=load(next(out.glob('*/metrics/'+tag+'/metrics.json')));lo=m['clock']['arm_clock_ns'];hi=lo+round(m['clock']['target_sim_duration_s']*1e9)
 queries=[e for e in rows if e['stage']=='global_view_search' and lo<=round(e['ros_s']*1e9)<=hi];answers=[]
 for e in queries:
  f=e['fields'];ix=np.flatnonzero(stamps==round(f['map_stamp_s']*1e9));matches=[int(i) for i in ix if hashlib.sha256(states[i].tobytes()).hexdigest()==f['map_state_sha256']]
  row=dict(ros_s=e['ros_s'],input_map_stamp_s=f['map_stamp_s'],input_map_state_sha256=f['map_state_sha256'],exact_map_versions=[int(versions[i]) for i in matches],online_has_proposal=f['q'] is not None)
  if not matches:row.update(comparable=False,reason='No matching recorded map-state SHA; no nearest-time substitution')
  elif f['q'] is not None:
   okay,blocked,n=search.direct(np.array(f['q_start']),np.array(f['q']),states[matches[0]]==1)
   observed=search.predict(np.array(f['q']),np.array(f['points']),states[matches[0]]==1)
   row.update(comparable=True,offline_reachable=okay,blocking_cells=blocked,edge_samples=n,offline_visible_cells=observed,agrees=okay and bool(observed),
    proof='Explicit measured-start to observer edge certified at<=1cm material displacement in the same r0 geometric model. This is a constructive path, also insertable as a valid PRM edge; no donated FREE evidence.')
  else:
   row.update(comparable=False,reason='A failed direct search needs a complete PRM detour search; not counted as an agreement.')
  answers.append(row);save(out/'lv4/observer_recheck'/(tag+'.json'),dict(rows=answers,scope='All actual logged queries, including failures; no accepted-only subsampling.'))
 result=dict(tag=tag,queries=len(queries),online_success=sum(x['online_has_proposal'] for x in answers),comparable=sum(x.get('comparable',False) for x in answers),agreed=sum(x.get('agrees',False) for x in answers),rows=answers,
  scope='Geometric r0 reachability only; full native velocity/acceleration/audits can still reject a reachable observation route.')
 save(out/'lv4/observer_recheck'/(tag+'.json'),result);print({k:v for k,v in result.items() if k!='rows'},flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('tag');a=p.parse_args();run(a.root,a.tag)

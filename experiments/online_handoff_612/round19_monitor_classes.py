"""Classify native stops using exact source versions, never nearest-map guesses."""
from pathlib import Path
import json,numpy as np
from functools import lru_cache
from round19_protocol import stage
from run_round8_regression import load

@lru_cache(maxsize=8)
def inputs(tag):
 rows=[json.loads(l) for l in (O/'snapshots'/tag/'float_map.monitor_inputs.jsonl').open()]
 signed={r['owner_ns']:r['stages']['freshness'] for r in load(O/'retained'/tag/'stage_snapshot_joins.json')['joins']}
 return rows,signed

def find(maps,stamp,version,wire=None):
 take=(maps['stamps']==int(stamp))&(maps['source_versions']==int(version))
 if wire is not None:take&=maps['wire_hashes']==wire
 ids=np.flatnonzero(take)
 if not len(ids):raise ValueError('Missing EXACT source-version grid, not substituting nearest timestamp')
 if len(ids)>1 and not np.all(maps['states'][ids]==maps['states'][ids[0]]):raise ValueError('Ambiguous version')
 return int(ids[0])

def monitor_index(tag,n,maps):
 rows,_=inputs(tag);t=n.get('decision_ros_ns',n['stamp_ns'])
 found=[r for r in rows if int(r['execution_stamp_ns'])==n['execution_stamp_ns'] and int(r['ros_ns'])==t and int(r['map_stamp_ns'])==n['grid_stamp_ns'] and int(r['joint_stamp_ns'])==n['joint_stamp_ns']]
 identities={(r['map_stamp_ns'],r['map_version'],r['tracking_bytes_sha256']) for r in found}
 if len(identities)!=1:raise ValueError('Actual monitor input identity not unique')
 stamp,version,wire=next(iter(identities));return find(maps,stamp,version,wire)

def signing_index(tag,owner,maps):
 _,signed=inputs(tag);s=signed[owner];return find(maps,s['map_stamp_ns'],s['map_version'],s['tracking_bytes_sha256'])


def run(root,tags):
 global R,O
 R=Path(root);O=stage(R);TAGS=list(tags);inputs.cache_clear()
 for tag in TAGS:
  p=O/'cache'/(tag+'_grids.npz')
  with np.load(p) as z:d={k:z[k] for k in z.files}
  order=np.lexsort((d['source_versions'],d['stamps']));np.savez_compressed(p,**{k:v[order] for k,v in d.items()})
 p=Path(__file__).with_name('round15_monitor_diagnostics.py');s=p.read_text()
 s=s.replace('hi=lo+60_000_000_000','hi=lo+round(m["clock"]["target_sim_duration_s"]*1e9)')
 s=s.replace("j=int(np.searchsorted(ts,n.get('grid_stamp_ns',when),side='right')-1)","j=monitor_index(tag,n,maps)")
 s=s.replace("k=int(np.searchsorted(ts,sign_map_ns if sign_map_ns else owner,side='right')-1)","k=signing_index(tag,owner,maps)")
 s=s.replace("elif nominal and nominal['lower_m']>=.005 and post is not None and post>=.005 and continued is not None and event.get('end_reason')=='settled':", "elif nominal and nominal['lower_m']>=.005 and post is not None and post>=.005 and continued is not None and continued['lower_m']>=.005 and event.get('end_reason')=='settled':")
 s=s.replace("else:category=7;reason=n['reason']", "else:category=7;reason='insufficient_continuation_or_interval_bound:'+n['reason']")
 module=dict(__name__='round19_monitor_analysis',__file__=str(p.resolve()),monitor_index=monitor_index,signing_index=signing_index);exec(compile(s,str(p),'exec'),module)
 module['analyze'](R,round_numbers=(19,),output_round=19,selected_tags=TAGS)

if __name__=="__main__":
 import argparse
 p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("tags",nargs="+");a=p.parse_args();run(a.root,a.tags)

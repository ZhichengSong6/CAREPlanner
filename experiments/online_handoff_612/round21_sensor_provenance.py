"""Attribute blocked-cell FREE stamps to recorded mapper-input sensor rays."""
import argparse
from pathlib import Path
from zipfile import ZipFile
from collections import defaultdict
import numpy as np
from round21_protocol import stage,enabled
from run_round8_regression import STUDY,load,save
from audit_mount_envelope import replay,open_bag
from ray_evidence import array,free_sample_points

def run(root):
 enabled('CARE_ROUND21_OFFLINE');out=stage(root)/'observers';targets=load(out/'inputs.json')['cells'];source=root/STUDY/'612_round19'
 for i in (1,2,3):
  tag='c629exg014e'+str(i);dest=out/(tag+'_first_free_rays.json')
  if dest.exists():continue
  with np.load(source/'xf/dependencies'/tag/'sensor_first_free.npz') as z:first=z['main'].copy()
  metrics=load(next(source.glob('*/metrics/'+tag+'/metrics.json')));arm=metrics['clock']['arm_clock_ns']
  from round21_xa import states
  joints=states(source/'retained'/tag/'native_original.zip');times=np.array(sorted(joints));qs=np.array([joints[int(t)][0] for t in times]);wanted=defaultdict(list)
  for cell in targets:
   if first[cell]:wanted[int(first[cell])].append(cell)
  rows={c:dict(cell=c,first_sensor_FREE_ns=int(first[c]),first_sensor_FREE_relative_s=(int(first[c])-arm)/1e9 if first[c] else None,ray_candidates=[]) for c in targets}
  last=max(wanted,default=0)
  with ZipFile(source/'retained'/tag/'native_original.zip') as z:
   with open_bag(z.read('run/geometry_observations.bag')) as bag:
    for _,msg,_ in bag.read_messages(topics=['/care_planner/perception/valid_interval_tof_rays']):
     stamp=msg.header.stamp.to_nsec()
     if stamp>last:break
     if stamp not in wanted:continue
     rays=array(msg)
     for sid in range(8):
      subset=rays[rays['sensor_id']==sid]
      if not len(subset):continue
      xyz=free_sample_points(subset,all_free=True,near_guard=True);valid=np.all((xyz>=replay.LO)&(xyz<=replay.LO+replay.RES*(np.array(replay.SHAPE)-1)),axis=1);ids=np.unique(replay.indices(xyz[valid])) if valid.any() else np.array([],int)
      seen=set(ids.tolist())
      for cell in wanted[stamp]:
       if cell not in seen:continue
       source_ns=int(subset['source_stamp_sec'][0])*10**9+int(subset['source_stamp_nsec'][0]) if 'source_stamp_sec' in subset.dtype.names else stamp;k=int(np.searchsorted(times,source_ns));k=min(max(1,k),len(times)-1);fraction=(source_ns-times[k-1])/float(times[k]-times[k-1]);q=qs[k-1]+fraction*(qs[k]-qs[k-1])
       rows[cell]['ray_candidates'].append(dict(sensor_id=sid,packet_ns=stamp,sensor_source_ns=source_ns,joint_q_rad=q.tolist(),joint_interpolation_bracket_ns=[int(times[k-1]),int(times[k])],scope='Recorded validated mapper-input rays whose native half-open25mm free lattice contains this cell at the actual sensor-FREE source stamp. Multiple candidate heads are retained, not assigned arbitrarily. G1 near-point guard is separately enforced by the mapper; this provenance is not a replay replacement for its write proof.'))
  report=dict(tag=tag,rows=list(rows.values()),exact_mapper_free_stamps=True,matching_ray_cells=sum(bool(r['ray_candidates']) for r in rows.values()),sensor_never_FREE=sum(not r['first_sensor_FREE_ns'] for r in rows.values()))
  save(dest,report);print('Cell ray provenance',tag,report['matching_ray_cells'],'/',len(targets),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);run(p.parse_args().root)

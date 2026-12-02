"""First actual sensor FREE and measured bootstrap use from retained native inputs."""
import argparse,csv,struct
from pathlib import Path
import numpy as np
from round19_protocol import stage
from round19_snapshots import backing,records,blob
from round18_s0 import current_table
from round14_prior_dependency import dependencies
from compute_fixed_mount_mask import RobotGeometry,distance
from audit_mount_envelope import replay
from run_round8_regression import STUDY,load,save

def sensor_writes(root,tag):
 out=stage(root)/'xf/dependencies'/tag;out.mkdir(parents=True,exist_ok=True);target=out/'sensor_first_free.npz'
 if target.exists():
  with np.load(target) as z:return z['main'],z['strict']
 prefix=stage(root)/'snapshots'/tag/'float_map';data,index=backing(prefix);rows=records(Path(index));first=np.zeros(replay.N,np.int64);finite=first.copy()
 dtype=np.dtype(dict(names=['xyz','confidence','occupancy','last','finite'],formats=[('<f4',3),'<f4','<f4','<f8','<f8'],offsets=[0,12,28,32,126],itemsize=135))
 for n,row in enumerate(rows):
  payload=blob(data,int(row['offset']),row['sha256'])
  if len(payload)!=57+135*replay.N:raise ValueError('Undeclared native full-float cell schema')
  a=np.frombuffer(payload,dtype=dtype,offset=57,count=replay.N)
  if n==0 and not np.allclose(a['xyz'],replay.COORDS,atol=1e-6):raise ValueError('Native float voxel order differs')
  free=(a['confidence']>.5)&(a['occupancy']<=.5)&(a['last']>=0)
  t=np.rint(np.maximum(a['last'],0)*1e9).astype(np.int64);use=free&((first==0)|(t<first));first[use]=t[use]
  tf=np.rint(np.maximum(a['finite'],0)*1e9).astype(np.int64);use=free&(a['finite']>=0)&((finite==0)|(tf<finite));finite[use]=tf[use]
 blob.cache_clear();np.savez_compressed(target,main=first,strict=finite)
 save(out/'sensor_scope.json',dict(unique_full_float_frames=len(rows),all_frames_retained=True,source='Actual mapper sensor confidence/occupancy/last_seen/last_finite bytes. Bootstrap confidence alone never counts as a sensor write.',threshold='sensor_confidence>.5 and occupancy<=.5'))
 return first,finite

def run(root,tag):
 out=stage(root);folder=out/'xf/dependencies'/tag;first,finite=sensor_writes(root,tag)
 entries=[r for p in out.glob('*/attempts/*.json') for r in load(p) if r.get('tag')==tag];row=entries[0]['registered']
 prior=load(Path(row['matched_prior_file']));ids=np.array(prior['cells'],dtype=int)
 if ids.ndim!=1:raise ValueError('Expected flat exact prior cell IDs')
 with np.load(root/STUDY/'612_round16/p2/closure/G1/variants.npz') as z:base=set(np.flatnonzero(z['P291']))
 if len(base)!=291:raise ValueError('Original291 cell set differs')
 extra=np.array([i not in base for i in ids]);xyz=replay.COORDS[ids]
 with np.load(out/'floor'/tag/(tag+'_physical.npz')) as z:t,q,dq=[z[k] for k in ('t_ns','q','dq')]
 rt=root/'.runtime_tmp'/tag/'baseline/fixed/runtime';g=RobotGeometry(rt/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf');_,table=current_table(root);links=list(table['links']);used=np.zeros(len(ids),np.int64);owners=np.full(len(ids),-1,int)
 for start in range(0,len(q),128):
  qq=q[start:start+128];tt=t[start:start+128];poses=g.poses(links,qq)
  for j,l in enumerate(links):
   d=np.full((len(qq),len(ids)),np.inf)
   for solid in g.geometry_by_link[l]:
    T=poses[l]@solid['origin'];local=np.einsum('nvi,nij->nvj',xyz[None]-T[:,None,:3,3],T[:,:3,:3]);d=np.minimum(d,distance(solid,local))
   inside=d<table['links'][l]['r_m'][0];hit=inside.any(0);at=tt[np.argmax(inside,axis=0)];change=hit&((used==0)|(at<used));used[change]=at[change];owners[change]=j
 main=first[ids];dep=dependencies(used,main);items=[dict(cell=int(k),center_m=xyz[i].tolist(),extra291=bool(extra[i]),first_use_ns=int(used[i]),sensor_free_ns=int(main[i]),strict_sensor_free_ns=int(finite[k]),dependent=bool(dep[i]),first_link=links[owners[i]] if owners[i]>=0 else None) for i,k in enumerate(ids)]
 result=dict(tag=tag,prior_cells=len(ids),extra_cells=int(extra.sum()),used_extra=int(((used>0)&extra).sum()),dependent_extra=int((dep&extra).sum()),dependent_extra_not_sensor_free_end=int((dep&extra&(main==0)).sum()),cells=items,source='Every retained measured physical state; threshold is current612 r(link,0); actual immutable mapper sensor bytes, not hypothetical bag re-delivery.')
 save(folder/'result.json',result);print(tag,'XF dependencies',result['used_extra'],result['dependent_extra'],flush=True);return result
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);p.add_argument('tag');a=p.parse_args();run(a.workspace,a.tag)

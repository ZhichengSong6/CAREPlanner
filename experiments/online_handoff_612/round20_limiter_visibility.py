"""Read-only actual-pose visibility of logged LV3 limiter cells; no control edits."""
import argparse,os
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from urdf_parser_py.urdf import URDF
from round20_protocol import stage
from run_round8_regression import STUDY,load,save
from audit_mount_envelope import replay
from validate_visibility_oracle import find_chain_joints,DEFAULT_SENSOR_FRAMES
from check_visibility_self_occlusion import load_collision_primitives
from path_seed_geometry import indices
from ray_prediction import predict

def run(root,tag):
 out=stage(root);old=root/STUDY/'612_round19';analysis=load(out/'lv3/online'/(tag+'.json'))
 rt=root/'.runtime_tmp'/tag/'baseline/fixed/runtime';urdf=rt/'src/arm_description/urdf'
 robot=URDF.from_xml_file(str(urdf/'Arm.urdf'));body=URDF.from_xml_file(str(urdf/'Arm_with_self_filter_collision.urdf'))
 prim=load_collision_primitives(body);node=SimpleNamespace(primitives=prim,chains=[find_chain_joints(body,'base_link',p['link']) for p in prim],sensors=[find_chain_joints(robot,'base_link',f) for f in DEFAULT_SENSOR_FRAMES])
 with np.load(out/'floor'/tag/(tag+'_physical.npz')) as z:times=z['t_ns'].copy();qs=z['q'].copy()
 with np.load(out/'cache'/(tag+'_grids.npz')) as z:stamps=z['stamps'].copy();states=z['states'].copy()
 prior=set(load(root/STUDY/'612_round14/matched_prior_1227.json')['cells']);donors={}
 for i in (1,2,3):
  donor='c629exg014e'+str(i)
  with np.load(old/'xf/dependencies'/donor/'sensor_first_free.npz') as z:first=z['main'].copy()
  m=load(next(old.glob('*/metrics/'+donor+'/metrics.json')));donors[donor]=(first,m['clock']['arm_clock_ns'])
 os.environ['CARE_REPAIR_VIS_PARITY']='true';os.environ['CARE_TOF_RENDER_NEAR']='.02'
 rows=[]
 for item in analysis['f_cells_by_seconds'][:10]:
  cell=item['cell'];at=item['example']['measured_ns'];qi=int(np.clip(np.searchsorted(times,at,'right')-1,0,len(times)-1));mi=int(np.clip(np.searchsorted(stamps,at,'right')-1,0,len(stamps)-1));state=states[mi]
  def near_free(xyz):
   ids=indices(xyz);valid=(ids>=0)&(ids<len(state));yes=np.zeros(len(ids),bool);yes[valid]=state[ids[valid]]==1;return yes
  prediction=predict(node,qs[qi],replay.COORDS[[cell]],replay.COORDS[state==2],no_return_free=True,near_free=near_free)
  source={d:dict(initial_source='bootstrap_prior' if cell in prior else 'outside_prior',sensor_FREE_s=(int(first[cell])-arm)/1e9 if first[cell] else None) for d,(first,arm) in donors.items()}
  rows.append(dict(cell=cell,seconds=item['seconds'],links=item['links'],logged_row=item['example']['row'],measurement_ns=at,physical_state_ns=int(times[qi]),map_ns=int(stamps[mi]),point_m=replay.COORDS[cell].tolist(),visible=bool(prediction and cell in prediction.get('observable_ids',[])),prediction=prediction,XG_sources=source))
 save(out/'lv3/limiter_visibility'/(tag+'.json'),dict(tag=tag,rows=rows,scope='Actual recorded physical pose at associated f sample, latest published classified map at that pose. Same production prediction function and G1 optics/guard. This read-only reconstruction is not an exact transaction-reader attribution or a unique active-limiter proof.'))
 print(tag,'limiter cells',len(rows),'predicted visible',sum(r['visible'] for r in rows),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);p.add_argument('tag');a=p.parse_args();run(a.workspace,a.tag)

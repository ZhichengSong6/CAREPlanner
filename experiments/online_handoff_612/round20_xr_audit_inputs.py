"""Read actual optimized audit inputs from native bag, never recreate a raw SCP topic."""
import argparse,json
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from audit_mount_envelope import open_bag
from round20_protocol import stage
from round20_impact import at
from round18_s0 import current_table
from run_round8_regression import load,save

def run(root,tag):
 out=stage(root);folder=out/'xr/audit_inputs';folder.mkdir(parents=True,exist_ok=True);cache=folder/(tag+'.npz')
 ledger=load(out/'xr/ledger'/(tag+'.json'));needed={int(e['fields'].get('audited_trajectory_stamp_ns',0)) for e in ledger['stop_events'] if e['kind']=='precommit_audit'}-{0}
 if not cache.exists():
  arrays={}
  with ZipFile(out/'retained'/tag/'native_original.zip') as z:
   with open_bag(z.read('run/geometry_observations.bag')) as bag:
    for _,msg,_ in bag.read_messages(topics=['/care_planner/optimized_trajectory']):
     stamp=msg.header.stamp.to_nsec()
     if stamp not in needed:continue
     data=np.array([[p.time_from_start.to_sec(),*p.positions,*p.velocities] for p in msg.points])
     if str(stamp) in arrays and not np.array_equal(arrays[str(stamp)],data):raise ValueError('Ambiguous audited trajectory input')
     arrays[str(stamp)]=data
  np.savez_compressed(cache,**arrays)
 _,model=current_table(root);rows=[]
 with np.load(cache) as data:
  for event in ledger['stop_events']:
   f=event['fields'];stamp=str(f.get('audited_trajectory_stamp_ns','0'));proof=f.get('vbc_evidence')
   if event['kind']!='precommit_audit' or stamp not in data or not proof:continue
   try:violations=json.loads(proof).get('violations',[])
   except ValueError:continue
   for v in violations:
    l=v.get('sweeping_link');k=v.get('sweep_eval_k',-1);a=data[stamp]
    if l not in model['links'] or not 0<=k<len(a) or a.shape[1]!=15:continue
    speed=float(abs(a[k,8:15])@np.array(model['links'][l]['lever_m']));reserve=at(model,l,speed);d=v.get('primitive_signed_distance_m')
    rows.append(dict(relative_s=event['relative_s'],audited_stamp_ns=int(stamp),link=l,node=int(k),trajectory_time_s=float(a[k,0]),in_brake_tail=bool(a[k,0]>.5+1e-9),q=a[k,1:8].tolist(),dq=a[k,8:15].tolist(),proxy_mps=speed,d_native_lower_m=d,old_r_m=reserve.get('r_m'),supported=reserve['supported'],cell=event.get('cell'),actual_input_cell_state=event.get('actual_input_cell_state'),rolled_back_after69=event.get('rolled_back_after69',False)))
 save(folder/(tag+'.json'),dict(tag=tag,rows=rows,actual_audited_paths_preserved=True,
  scope='Exact optimized_trajectory bag inputs and native VBC witness lower. Proxy r is evaluated at the logged node; continuous-interval guard may use an enclosing speed. No absent raw candidate message is synthesized.'))
 print(tag,'actual audit witness nodes',len(rows),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);p.add_argument('tag');a=p.parse_args();run(a.workspace,a.tag)

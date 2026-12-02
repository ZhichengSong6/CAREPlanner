"""Causal P2 shortcut and C2 quintic spline; never grant evidence before its view."""
import argparse
from pathlib import Path
import numpy as np
from scipy.interpolate import PPoly
import yaml
from round19_protocol import stage,W
from round17_closure import source_inputs
from round14_bootstrap import packed
from round19_calibration import candidate_paths
from round18_s0 import current_table
from round18_time import solve_group
from score_hard_floor import nearest_unknown
from brake_start_envelope import geometry
from brake_start_trials import MODEL
from run_round8_regression import STUDY,load,save

def run(root):
    out=stage(root)/'time/P2';out.mkdir(parents=True,exist_ok=True)
    model,_,_=source_inputs(root);oldfile,old=current_table(root);r1=load(candidate_paths(stage(root)/'r1')[0]);g,_=geometry(W/MODEL)
    cfg=yaml.safe_load((W/'src/egocentric_arm_planner/config/planner_c5_5_vbc_gcdf_regime.yaml').read_text());velocity=np.array([cfg['mpc']['joint_velocity_limits'][j] for j in old['joint_names']]);rows=[]
    for name,source in [('M56','paths'),('Pd175','uniform_paths')]:
      for mode in ('h','r0'):
        dest=out/(name+'_'+mode);dest.mkdir(exist_ok=True)
        if (dest/'report.json').exists():rows.append(load(dest/'report.json'));continue
        donor=root/STUDY/'612_round18/p2'/source/(name+'_'+mode);record=load(donor/'result.json')
        if not record['arrived']:raise ValueError('No serial donor witness')
        with np.load(donor/'path.npz') as z:q=z['q'];known=z['known'];map_ids=z['map_ids']
        stops=sorted(set([0,len(q)-1]+[v['path_end_node'] for v in record['viewpoints']]))
        bit=1 if mode=='h' else 2
        def edge(a,b,k):
            n=max(2,int(np.ceil(float(np.max(model.lever@abs(b-a)))/.005)))
            qq=np.linspace(a,b,n+1);hard,reserve,valid=model.requirements(qq)
            req=hard if mode=='h' else reserve
            return bool(np.all(valid&bit) and not np.any(req&~packed(k)))
        vertices=[q[0]];maps=[];shortcut_attempts=0
        for start,end in zip(stops[:-1],stops[1:]):
            current=start
            while current<end:
                target=end;kid=int(map_ids[current+1]);k=known[kid]
                while True:
                    shortcut_attempts+=1
                    if edge(q[current],q[target],k):break
                    if target==current+1:raise ValueError('Serial edge failed independent causal shortcut audit')
                    target=current+max(1,(target-current)//2)
                if np.linalg.norm(q[target]-vertices[-1])>1e-10:
                    vertices.append(q[target]);maps.append(kid)
                current=target
        vertices=np.array(vertices);lengths=np.linalg.norm(np.diff(vertices,axis=0),axis=1);knots=np.r_[0,np.cumsum(lengths)]
        coefficients=np.zeros((6,len(lengths),7))
        for i,L in enumerate(lengths):
            d=vertices[i+1]-vertices[i];coefficients[:,i]=np.array([6*d/L**5,-15*d/L**4,10*d/L**3,np.zeros(7),np.zeros(7),vertices[i]])
        curve=PPoly(coefficients,knots);parameters=[];ids=[]
        for i,L in enumerate(lengths):
            n=max(12,int(np.ceil(float(np.max(model.lever@abs(vertices[i+1]-vertices[i])))/.004)))
            s=np.linspace(knots[i],knots[i+1],n+1)
            parameters.extend(s[:-1]);ids.extend([maps[i]]*n)
        parameters.append(knots[-1]);ids.append(maps[-1]);s=np.array(parameters);ix=np.array(ids);qq=curve(s)
        # A quintic smoothstep only reparameterizes each certified straight edge:
        # no spline overshoot, no foreign K, C2 rests at every retained view/corner.
        data=dict(q=qq,s=s,qs=curve(s,1),qss=curve(s,2),length_weights=np.linalg.norm(np.diff(qq,axis=0),axis=1),zero_endpoint_tangents=True)
        states=np.where(known,1,0).astype(np.uint8);dist,cells=nearest_unknown(g,list(old['links']),qq,states,ix)
        results=[]
        for group,table in [('T1',old),('T1R',r1),('T4',old)]:
            row=solve_group(data,dist,table,group,np.full(7,.5),velocity);row.update(variant=name,distance_requirement=mode,map='causal_K');results.append(row)
        np.savez_compressed(dest/'smooth.npz',**data,map_ids=ix,vertices=vertices,vertex_map_ids=np.array(maps),spline_coefficients=coefficients,spline_knots=knots,distances=dist)
        report=dict(variant=name,mode=mode,arrived=True,original_nodes=len(q),shortcut_vertices=len(vertices),observations_retained=len(record['viewpoints']),
          original_joint_length_rad=float(np.linalg.norm(np.diff(q,axis=0),axis=1).sum()),shortcut_joint_length_rad=float(lengths.sum()),
          shortcut_attempts=shortcut_attempts,material_edge_sample_bound_m=.005,minimum_distance_m=float(dist.min()),
          map_rule='Every transit uses only K available after preceding retained observation; every donor view retained. No terminal-map substitution.',
          smoothness='C2 piecewise quintic, zero first and second derivatives at every vertex; nonnegative monotone smoothstep stays on each certified straight edge.',
          timing_scope='Finite-grid fixed-path optimistic motion times; sensor dwell/compute latency omitted. Rest at retained corners follows the C2 geometry; no claim of globally shortest sensing strategy.',results=results)
        save(dest/'report.json',report);rows.append(report);print(name,mode,'vertices',len(vertices),'length_rad',sum(lengths),'times',[(r['group'],r.get('strict_time_s')) for r in results],flush=True)
    save(out/'summary.json',rows)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);run(p.parse_args().workspace)

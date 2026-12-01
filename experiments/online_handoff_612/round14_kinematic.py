"""Kinematic-only brake inclusion and independent feasibility on preserved QPs."""
import argparse,json,time
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import vstack
from round13_qp_conflicts import matrix,conflicts
from run_round8_regression import STUDY,load,save


def braking(q0,previous,acceleration,velocity,lo,hi,dt,intervals,nodal=True):
    q=np.asarray(q0,float).copy();v=np.asarray(previous,float).copy();positions=[];speeds=[]
    if np.any(q<lo-1e-10) or np.any(q>hi+1e-10):return None,'brake_joint_limit'
    if np.any(abs(v)>velocity+1e-10):return None,'brake_initial_hardware_speed'
    steps=max(intervals,int(np.ceil(np.max(abs(v)/(acceleration*dt)))))
    for k in range(steps):
        next_v=np.sign(v)*np.maximum(0.,abs(v)-acceleration*dt)
        q+=dt*(.5*(v+next_v) if nodal else next_v)
        if np.any(q<lo-1e-10) or np.any(q>hi+1e-10):return None,'brake_joint_limit'
        if k<intervals:positions.append(q.copy());speeds.append(next_v.copy())
        v=next_v
    return (np.asarray(positions),np.asarray(speeds)),'brake_included'


def apply(problem,enabled,limits):
    if not enabled:return problem,None
    result=dict(problem);a=matrix(problem['A']);nq=a.shape[0];K=nq//7
    dt=-2*float(a[0,nq]);nodal=True
    if K>1 and not a[7,nq]:dt=-float(a[0,nq]);nodal=False
    prev=.5*(np.asarray(problem['h_l'][:7])+np.asarray(problem['h_u'][:7]));q0=np.asarray(problem['b'][:7])-(.5*dt*prev if nodal else 0.)
    acceleration=(np.asarray(problem['h_u'][:7])-np.asarray(problem['h_l'][:7]))/(2*dt)
    B,reason=braking(q0,prev,acceleration,*limits,dt,K,nodal)
    if B is None:return result,dict(reason=reason)
    lower=np.asarray(problem['x_l']).copy();upper=np.asarray(problem['x_u']).copy()
    for start,value in [(0,B[0].ravel()),(nq,B[1].ravel())]:
        lower[start:start+nq]=np.minimum(lower[start:start+nq],value)
        upper[start:start+nq]=np.maximum(upper[start:start+nq],value)
    hl=np.asarray(problem['h_l']).copy();hu=np.asarray(problem['h_u']).copy()
    hl[nq:nq+7]=np.minimum(hl[nq:nq+7],B[1][-1]);hu[nq:nq+7]=np.maximum(hu[nq:nq+7],B[1][-1])
    result.update(x_l=lower.tolist(),x_u=upper.tolist(),h_l=hl.tolist(),h_u=hu.tolist())
    return result,dict(reason=reason,positions=B[0].tolist(),speeds=B[1].tolist(),dt_s=dt,
        q0=q0.tolist(),previous_command=prev.tolist(),acceleration=acceleration.tolist())


def feasible(p):
    g,a=matrix(p['G']),matrix(p['A']);lo=np.asarray(p['h_l']);hi=np.asarray(p['h_u'])
    iu=abs(hi)<1e20;il=abs(lo)<1e20
    bounds=[(None if l< -1e20 else l,None if u>1e20 else u) for l,u in zip(p['x_l'],p['x_u'])]
    before=time.perf_counter();r=linprog(np.zeros(a.shape[1]),A_ub=vstack([g[iu],-g[il]]),b_ub=np.r_[hi[iu],-lo[il]],A_eq=a,b_eq=p['b'],bounds=bounds,method='highs')
    return bool(r.success),(time.perf_counter()-before)*1e3,r


def main(root):
    out=root/STUDY/'612_round14';out.mkdir(exist_ok=True)
    previous=root/STUDY/'612_round13';results=[]
    inputs=load(previous/'qp_conflicts.json')+load(previous/'new_qp_conflicts.json')
    import yaml
    for ordinal,row in enumerate(inputs,1):
        source=Path(row['source']);p=load(source);runtime=source.parents[3]
        config=yaml.safe_load((runtime/'src/egocentric_arm_planner/config/planner_c5_5_vbc_gcdf_regime.yaml').read_text())
        mpc=config.get('mpc',config.get('local_sparse_scp_planner_node',{}).get('mpc',{}))
        if not mpc:raise ValueError('Missing hardware limits '+str(runtime))
        joints=['joint1','joint2','joint3','joint4','wrist_joint1','wrist_joint2','wrist_joint3']
        velocity=np.array([mpc['joint_velocity_limits'][j] for j in joints]);margin=config['local_planner'].get('joint_position_margin',0.)
        lo=np.array([mpc['joint_position_limits'][j]['lower']+margin for j in joints]);hi=np.array([mpc['joint_position_limits'][j]['upper']-margin for j in joints])
        modified,brake=apply(p,True,(velocity,lo,hi));ok,ms,_=feasible(modified);_,off_ms,_=feasible(p)
        remain=conflicts(modified) if not ok else dict(conflicts=[])
        before=row['conflicts'];families=sorted({x['family'] for x in before})
        mechanism='material_speed_auxiliary_initial_floor' if 'unified_material_speed' in families else 'executable_velocity_radius_vs_acceleration'
        result=dict(sample=f'Q{ordinal:02}',source_round=12 if ordinal<=4 else 13,tag=row['tag'],source=str(source),
            mechanism=mechanism,on_feasible=ok,remaining_families=sorted({x['family'] for x in remain['conflicts']}),
            off_identity=apply(p,False,(velocity,lo,hi))[0] is p,brake=brake,on_lp_ms=ms,off_lp_ms=off_ms,
            method='HiGHS linear feasibility, not native QP solve timing')
        import subprocess
        on_file=out/(f'Q{ordinal:02}_on.json');save(on_file,modified)
        trial={}
        for mode,path in [('off',source),('on',on_file)]:
            replay=subprocess.run(['/tmp/c624_replay_qp',str(path)],capture_output=True,text=True,check=True,timeout=30)
            trial[mode]=json.loads(replay.stdout)
        result['native_qp']=trial
        results.append(result);save(out/'e3_replay.json',results);print(result['sample'],mechanism,ok,result['remaining_families'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('workspace',type=Path);args=parser.parse_args();main(args.workspace)

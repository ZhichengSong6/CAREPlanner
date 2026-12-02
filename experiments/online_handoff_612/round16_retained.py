"""Finish read-only physical summaries from retained arrays after runtime cleanup."""
import argparse
from pathlib import Path
import numpy as np
from compute_fixed_mount_mask import RobotGeometry,distance
from brake_start_trials import kinematics
from audit_mount_envelope import replay
from round15_p2_stop_probe import CELLS
from round16_evidence import X,A,Y,metric,output
from run_round8_regression import STUDY,load,save

W=Path(__file__).resolve().parents[2]
MODEL='src/arm_description/urdf/Arm_with_self_filter_collision.urdf'

def mount(g,q,mask):
    transforms=g.poses(['link1'],q)['link1'];result=[]
    for cell in mask['voxels']:
        xyz=np.asarray(cell['center_m']);cid=int(np.ravel_multi_index(cell['index'],replay.SHAPE));ds=[];bounds=[];flange=None
        for p in g.geometry_by_link['link1']:
            T=transforms@p['origin'];R=T[:,:3,:3];local=np.einsum('ni,nij->nj',xyz-T[:,:3,3],R);ds.append(distance(p,local));geom=p['geometry']
            extent=abs(R[:,2])@(np.asarray(geom.size)/2) if p['type']=='box' else abs(R[:,2,2])*geom.length/2+np.linalg.norm(R[:,2,:2],axis=1)*geom.radius
            bounds.append((p['name'],T[:,2,3]-extent-(xyz[2]+.025)-.01))
            if p['name']=='link1_lower_flange':
                if not np.allclose(abs(R[:,2,2]),1.):raise ValueError('Flange axis changed')
                radial=np.maximum(np.linalg.norm(np.maximum(abs(T[:,:2,3]-xyz[:2])-.025,0.),axis=1)-geom.radius,0.)
                vertical=np.maximum(abs(T[:,2,3]-xyz[2])-geom.length/2-.025,0.);flange=np.hypot(radial,vertical)-.01
        exception=cid in CELLS;d=np.stack(ds).min(axis=0)
        if not exception and any(np.any(bound<flange-1e-10) for name,bound in bounds if name!='link1_lower_flange'):raise ValueError('Closer link1 body not excluded')
        result.append(dict(cell=cid,exception=exception,center_min_m=float(d.min()),center_max_m=float(d.max()),envelope_cube_gap_min_m=None if exception else float(flange.min())))
    return dict(cells=result,exceptions=9,other_13_min_gap_m=min(r['envelope_cube_gap_min_m'] for r in result if not r['exception']),
        violations=[r for r in result if (r['exception'] and max(abs(r['center_min_m']-.0045),abs(r['center_max_m']-.0045))>1e-8) or (not r['exception'] and r['envelope_cube_gap_min_m']<=0)])

def run(root):
    out=output(root);g=RobotGeometry(W/MODEL);links,levers=kinematics(g);lever=np.array([levers[l] for l in links]);mask=load(root/STUDY/'612_round2/fixed_mount_voxels.json')
    if g.sha!=mask['urdf_sha256']:raise ValueError('Mask geometry hash changed')
    sources={p.parent.name:p for p in out.glob('*/metrics/*/*_physical.npz')}
    for tag in A+Y+X:
        try:_,folder=metric(root,tag);sources[tag]=folder/(tag+'_physical.npz')
        except ValueError:pass
    mounts=[]
    for tag,path in sorted(sources.items()):
        with np.load(path) as z:t,q,dq=z['t_ns'],z['q'],z['dq']
        if tag.startswith('c626'):
            r=dict(tag=tag,samples=len(q),geometry_sha256=g.sha,**mount(g,q,mask));save(out/'s6'/(tag+'.json'),r);mounts.append(r)
        p=out/'pg'/(tag+'.json')
        if p.exists():
            j=load(p);lo=load(path.parent/'metrics.json')['clock']['arm_clock_ns'];speed=(abs(dq)@lever.T).max(axis=1)
            for s in j['segments']:
                use=(t>=lo+round(s['start_sim_s']*1e9))&(t<=lo+round(s['end_sim_s']*1e9))
                s['max_material_speed_bound_mps']=float(speed[use].max()) if use.any() else None
            save(p,j)
    save(out/'s6/summary.json',dict(windows=mounts,violations=sum(bool(r['violations']) for r in mounts)))
    cross=[]
    for tag in X:
        folder=out/'c'/tag;summary=load(folder/'summary.json');_,met=metric(root,tag)
        trajectories=load(met/'window_scores'/(tag+'.json'))['timeline']['trajectories'];timeline={int(r['exec_ns']):r for r in trajectories}
        total=0.;bad=np.zeros(7);unsupported=np.zeros(7);worst=None
        for r in summary['records']:
            z=np.load(folder/(str(r['owner'])+'.npz'));t=z['t'];delta=np.diff(t);active=np.max(abs(z['v'][:-1]),axis=1)>.01
            nxt=timeline[r['owner']].get('next_exec_ns');cut=(nxt-r['owner'])/1e9 if nxt is not None else np.inf
            # Count a signed owner only until the next signature, never sum overlapping brake tails.
            weight=np.minimum(delta,np.maximum(cut-t[:-1],0.))*active;total+=float(weight.sum())
            reserve=z['reserve'][:-1];deficit=reserve-z['distances'][:-1]
            bad+=(weight[:,None]*(deficit>0)).sum(axis=0);unsupported+=(weight[:,None]*~np.isfinite(reserve)).sum(axis=0)
            finite=np.where(np.isfinite(deficit),deficit,-np.inf);i,j=np.unravel_index(finite.argmax(),finite.shape)
            if worst is None or finite[i,j]>worst['deficit_m']:
                worst=dict(owner=r['owner'],phase_s=float(t[i]),link=links[j],speed_mps=float(z['material_speed'][i,j]),distance_m=float(z['distances'][i,j]),reserve_m=float(reserve[i,j]),deficit_m=float(finite[i,j]))
        with np.load(met/(tag+'_physical.npz')) as z:
            ns=z['t_ns'];dq=z['dq'];acc=np.diff(dq,axis=0)/(np.diff(ns)*1e-9)[:,None]
            measured=dict(max_speed_rad_s=abs(dq).max(axis=0).tolist(),max_acceleration_rad_s2=abs(acc).max(axis=0).tolist(),acceleration_estimator='Unfiltered finite difference of native1ms measured joint velocities; includes physical actuator transitions')
        cross.append(dict(tag=tag,checks=summary['checks'],motion_signed_s=total,
            violating_fraction_by_link=dict(zip(links,(bad/total).tolist())),unsupported_fraction_by_link=dict(zip(links,(unsupported/total).tolist())),
            worst=worst,measured=measured,scope='Owner-clipped signed motion10ms samples, segment-start native map; not actual occupied physical-time fraction'))
    save(out/'c/retained_detail.json',dict(windows=cross,only_gate_rejections=None,reason='c3-c7 receiving production service transaction replay incomplete; unique-gate count not identifiable'))
    print('mount_windows',len(mounts),'violations',sum(bool(r['violations']) for r in mounts),'cross',len(cross),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);run(p.parse_args().workspace)

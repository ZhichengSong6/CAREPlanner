"""Re-bin full physical I1 roles for R19; no validation exposure or fit occurs here."""
import argparse,hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from round19_protocol import W,stage,enabled
from round19_calibration import NODES
from round9_physical_sources import Trial
from j1_brake_holdout import stop_evidence
from calibrate_tracking_envelope import displacements
from run_round8_regression import STUDY,load,save,digest

def pools(root):
    p=root/STUDY
    yield 'R0_main',p/'612_round17/calibration/R0/main'
    yield 'R0_old_v1',p/'612_round17/calibration/R0/independent'
    yield 'R0_old_v2',p/'612_round17/calibration/R0/v2_all_source_phases/independent'
    for setting in ('slow','fast'):yield 'SV_'+setting,p/'612_round16/sv/speed_stops'/setting/'main'
    yield 'R19_main',stage(root)/'r1/main'

def measure(job):
    root,name,cohort,file=job;dest=stage(root)/'r1/features'/name/file.name
    if dest.exists() and load(dest).get('valid') and load(dest).get('raw_trial_sha256')==digest(file):return load(dest)
    try:
        import audit_g2_material as ag
        ag.EDGES=NODES
        x=Trial(cohort,file);tail,physical=stop_evidence(x)
        # A large diagnostic allowance avoids refinement conditioned on an old
        # table. Every recorded upper is the unchanged same-material triangle
        # e(origin)+remaining primitive-surface path length, not a physical max.
        design=load(cohort/'design.json');links=design['links']
        dummy=dict(hard_floor_m=.005,links={l:dict(lever_m=design['lever_m'][l],max_calibrated_speed_mps=16.,
            e_m=[0.]*len(NODES),s_m=[100.]*len(NODES),r_m=[100.005]*len(NODES)) for l in links})
        audit=ag.audit((cohort,file,dummy),trial=x,physical_tail=tail)
        e_rows=[];physical_rows=[];domains={}
        for link,solid,act,post,roles,inds in ag.geometry_rows(x):
            lev=np.array(design['lever_m'][link]);speed=abs(x.phy['v'])@lev
            if len(tail):
                from brake_start_envelope import geometry
                from brake_start_trials import MODEL
                g,_=geometry(W/MODEL);tg=g.poses([link],np.vstack((tail['q'],tail['post_q'])))[link];a,b=np.split(tg,2)
                act=np.concatenate((act,a));post=np.concatenate((post,b))
            step=displacements(act,post,solid)[1]
            if len(step)>1:step[:-1]+=displacements(post[:-1],act[1:],solid)[1]
            path=np.cumsum(step[::-1])[::-1]
            phase_speed=speed[inds];bins=np.searchsorted(NODES,phase_speed)
            for bi in np.unique(bins):
                ids=np.flatnonzero(bins==bi)
                if bi>=len(NODES):raise ValueError('Physical speed above grid')
                j=int(ids[np.argmax(path[ids])]);physical_rows.append(dict(link=link,bin=int(bi),upper_m=float(path[j]),source_ns=int(x.ns[inds[j]]),speed_mps=float(phase_speed[j]),sources=len(ids)))
            role_max={}
            for ids,poses,anchor,role in roles:
                if not len(ids):continue
                v=(abs(x.phy['v'])@lev if role=='measured' else abs(x.sv)@lev if role=='signed' else abs(x.prior[:,8:15])@lev)[inds[ids]]
                bs=np.searchsorted(NODES,v);err=displacements(poses[ids],act[ids],solid)[1]
                role_max[anchor+'/'+role]=float(v.max())
                for bi in np.unique(bs):
                    ix=np.flatnonzero(bs==bi);winner=int(ix[np.argmax(err[ix])]);e_rows.append(dict(link=link,bin=int(bi),upper_m=float(err[winner]),source=anchor+'/'+role,source_ns=int(x.ns[inds[ids[winner]]])))
            domains[link]=role_max
        result=dict(valid=True,index=x.record['index'],identity=x.identity_record(),physical_stop=physical,
            actual_trigger_speed_mps={l:float(abs(x.phy['v'][np.searchsorted(x.ns,x.native['trigger_ns'])])@np.array(design['lever_m'][l])) for l in links},
            role_cells=audit['cells'],physical_phase_cells=physical_rows,tracking_cells=e_rows,role_maxima=domains,
            raw_trial_sha256=digest(file),raw_npz_sha256=digest(file.with_suffix('.npz')),
            coverage='All original I1 origins plus every recorded1ms physical source from trigger-50ms through braking; same primitive material conservative path upper',
            physical_upper_is_not_measured_maximum=True)
    except (ValueError,KeyError,IndexError) as e:result=dict(valid=False,index=int(file.stem),error=type(e).__name__+': '+str(e),raw_trial_sha256=digest(file))
    result.update(pool=name,cohort=str(cohort));save(dest,result);return result

def run(root,workers=2):
    enabled('CARE_ROUND19_CALIBRATION');jobs=[]
    for name,c in pools(root):jobs.extend((root,name,c,p) for p in sorted((c/'trials').glob('*.json')))
    with ProcessPoolExecutor(workers) as pool:
        records=[]
        for i,r in enumerate(pool.map(measure,jobs)):
            records.append(dict(pool=r['pool'],index=r['index'],valid=r['valid'],error=r.get('error')))
            if i%50==0:print('R19 feature audit',i+1,'/',len(jobs),flush=True)
    save(stage(root)/'r1/features_summary.json',dict(records=records,required_old_trials=1692,new_main_complete=sum(r['pool']=='R19_main' for r in records)))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);p.add_argument('--workers',type=int,default=2);a=p.parse_args();run(a.workspace,a.workers)

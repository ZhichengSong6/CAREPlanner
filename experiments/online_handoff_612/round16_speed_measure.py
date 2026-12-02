"""Measure prospective speed stops without refitting or approving a deployed table."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from brake_start_envelope import geometry
from brake_start_trials import MODEL,kinematics
from calibrate_tracking_envelope import displacements
from round9_physical_sources import Trial
from run_round8_regression import STUDY,load,save,digest

W=Path(__file__).resolve().parents[2]

def measure(job):
    root,setting,path=job
    cohort=path.parent.parent;out=cohort.parent/'measured'/path.name
    if out.exists():return load(out)
    row=load(cohort/'design.json')['rows'][int(path.stem)]
    result=dict(index=row['index'],setting=setting,link=row['target_link'],target_speed_mps=row['target_speed_mps'],source_sha256=digest(path))
    try:
        trial=Trial(cohort,path);g,points=geometry(W/MODEL);link=row['target_link']
        lever=np.array(kinematics(g)[1][link])
        t=trial.ns;trigger=trial.native['trigger_ns'];idx=int(np.searchsorted(t,trigger))
        q=trial.phy['q'];post=trial.phy['post_q']
        poses=g.poses([link],np.vstack((q,post,trial.prior[:,1:8],trial.issued[:,1:8])))[link]
        actual,after,prior,issued=np.split(poses,4)
        future=np.stack((actual[idx:],after[idx:]),axis=1).reshape(-1,4,4)
        lo,hi=displacements(np.broadcast_to(actual[idx],future.shape),future,points[link])
        active=trial.active[trial.owned_prior[trial.active]]
        err=displacements(prior[active],actual[active],points[link])[1] if len(active) else np.array([])
        brake=trial.braking
        brake_err=displacements(issued[brake],actual[brake],points[link])[1] if len(brake) else np.array([])
        source_hi=0.
        for i in trial.observed_sources:
            tail=np.stack((actual[i:],after[i:]),axis=1).reshape(-1,4,4)
            source_hi=max(source_hi,float(displacements(np.broadcast_to(actual[i],tail.shape),tail,points[link])[1].max()))
        speed=float(abs(trial.phy['v'][idx])@lever)
        result.update(valid=True,censored=trial.native['preempted_before_injection'],actual_trigger_ns=trigger,
            actual_speed_mps=speed,in_target_band=.9*row['target_speed_mps']<=speed<=1.1*row['target_speed_mps'],
            stop_lower_m=float(lo.max()),stop_upper_m=float(hi.max()),source_age_50ms_stop_upper_m=source_hi,
            tracking_upper_m=float(max(np.max(err) if err.size else 0.,np.max(brake_err) if brake_err.size else 0.)),
            samples=len(t),contacts=0,initial_pose_adjustment_rad=row.get('initial_pose_adjustment_rad'),
            native_receipt=trial.native,identity=trial.identity_record())
    except Exception as exc:result.update(valid=False,error=str(exc))
    save(out,result);return result

def run(root,workers):
    base=root/STUDY/'612_round16/sv/speed_stops';jobs=[]
    for setting in ('slow','fast'):
        for path in sorted((base/setting/'main/trials').glob('*.json')):jobs.append((root,setting,path))
    with ProcessPoolExecutor(max_workers=workers) as ex:rows=list(ex.map(measure,jobs,chunksize=1))
    table=[]
    for setting in ('slow','fast'):
        design=load(base/setting/'main/design.json')
        for link in design['links']:
            for speed in (.05,.1,.2,.3):
                allrows=[r for r in rows if r['setting']==setting and r['link']==link and r['target_speed_mps']==speed]
                good=[r for r in allrows if r['valid'] and not r['censored'] and r['in_target_band']]
                table.append(dict(setting=setting,link=link,target_speed_mps=speed,planned=12,completed=len(allrows),
                    usable=len(good),censored=sum(r.get('censored',False) for r in allrows),
                    off_band=sum(r.get('valid',False) and not r.get('in_target_band',False) for r in allrows),
                    errors=[r for r in allrows if not r['valid']],
                    max_stop_m=max([r['stop_upper_m'] for r in good] or [0.]),
                    max_source_age_stop_m=max([r['source_age_50ms_stop_upper_m'] for r in good] or [0.]),
                    max_tracking_m=max([r['tracking_upper_m'] for r in good] or [0.])))
    result=dict(trials=len(rows),table=table,rows=rows,coverage_passed=all(r['usable']>=10 for r in table),
        scope='Prospective diagnostic speed bands; unconditioned native vetoes retained as censored. No fit or deployment. Upper bounds use complete primitive surface rotation remainder at native 1ms pre/post poses. Issued tracking references only; source-age stop also measured separately.')
    save(base/'summary.json',result)
    print('measured',len(rows),'coverage',result['coverage_passed'],'short',[(r['setting'],r['link'],r['target_speed_mps'],r['usable']) for r in table if r['usable']<10],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);p.add_argument('--workers',type=int,default=2);a=p.parse_args();run(a.workspace,a.workers)

"""Full50ms source-age phases, including phases absent from10ms JointState packets."""
from pathlib import Path
import numpy as np
from brake_start_trials import EDGES,MODEL
from brake_start_envelope import geometry
from calibrate_tracking_envelope import displacements
from round9_physical_sources import Trial,W,LINKS
from j1_brake_holdout import stop_evidence
from run_round8_regression import load,save,digest


def measure(job):
    folder,file=job;dest=folder/'source_phases'/file.name
    if dest.exists():
        old=load(dest)
        if old['trial_sha256']==digest(file):return old
    x=Trial(folder,file);tail,physical=stop_evidence(x)
    first=np.flatnonzero(x.ns>=x.native['trigger_ns']-50_000_000)
    past=first[x.ns[first]<=x.native['trigger_ns']]
    future=np.flatnonzero(x.ns>=x.native['trigger_ns'])
    q_future=np.vstack((x.phy['q'][future],x.phy['post_q'][future]))
    if len(tail):q_future=np.vstack((q_future,tail['q'],tail['post_q']))
    g,solids=geometry(W/MODEL)
    all_q=np.vstack((x.phy['q'][past],x.phy['q'][future[:1]],q_future))
    poses=g.poses(LINKS,all_q);result={};n=len(past)
    design=load(folder/'design.json')
    for link in LINKS:
        source=poses[link][:n];trigger=poses[link][n:n+1];later=poses[link][n+1:]
        stop=float(displacements(np.broadcast_to(trigger,later.shape),later,solids[link])[1].max())
        shift=displacements(source,np.broadcast_to(trigger,source.shape),solids[link])[1]
        upper=stop+shift
        lever=np.asarray(design['lever_m'][link])
        speeds={'measured':abs(x.phy['v'][past])@lever,'signed':abs(x.sv[past])@lever}
        bins=[None]*len(EDGES)
        for role,v in speeds.items():
            index=np.searchsorted(EDGES,v,side='left')
            for b in np.unique(index):
                if b>=len(EDGES):raise ValueError('Source speed above every recorded bin')
                ids=np.flatnonzero(index==b);j=int(ids[np.argmax(upper[ids])])
                entry=dict(upper_m=float(upper[j]),trigger_stop_upper_m=stop,origin_shift_upper_m=float(shift[j]),
                    role=role,source_ns=int(x.ns[past[j]]),trigger_ns=int(x.native['trigger_ns']),
                    age_ms=float((x.native['trigger_ns']-x.ns[past[j]])/1e6),speed_mps=float(v[j]))
                if bins[b] is None or entry['upper_m']>bins[b]['upper_m']:bins[b]=entry
        result[link]=bins
    record=dict(index=x.record['index'],trial_sha256=digest(file),links=result,physical_stop=physical,
        source_phases=len(past),method='Every1ms physical source in prior50ms, trigger-to-rest plus origin-shift triangle on same material; measured and signed speed roles')
    save(dest,record);return record


def enlarge_from_training(model, records):
    """Training only, fixed1.2 coefficient; never accepts holdout rows."""
    changes=[]
    for link,tab in model['links'].items():
        for b,old in enumerate(tab['s_m']):
            if old is None:continue
            values=[r['links'][link][b] for r in records if r['links'][link][b] is not None]
            high=max([old]+[1.2*v['upper_m'] for v in values])
            if b:high=max(high,tab['s_m'][b-1])
            if high>old:changes.append(dict(link=link,bin=b,old_s_m=old,new_s_m=high))
            tab['s_m'][b]=high;tab['r_m'][b]=model['hard_floor_m']+tab['e_m'][b]+high
    model['all_1ms_source_phase_fit']=dict(trials=len(records),maximum_source_age_s=.05,
        factor=1.2,changes=changes,independent_rows_used=False)
    return model


def violations(model, record):
    result=[]
    for link,bins in record['links'].items():
        tab=model['links'][link]
        for b,v in enumerate(bins):
            if v is None or v['speed_mps']>tab['max_calibrated_speed_mps']:continue
            bound=tab['s_m'][b]
            if bound is None or v['upper_m']>bound+1e-10:
                result.append(dict(link=link,bin=b,upper_m=v['upper_m'],allowed_s_m=bound,
                                   scope='Conservative source-phase enclosure, not by itself a physical lower-witness overrun'))
    return result

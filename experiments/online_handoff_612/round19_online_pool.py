"""Retain available online source-to-stop components before freezing R1."""
import argparse
from pathlib import Path
import numpy as np
from round19_protocol import stage,W
from round19_calibration import NODES
from round18_s0 import current_table
from brake_start_envelope import geometry
from brake_start_trials import MODEL
from calibrate_tracking_envelope import displacements
from run_round8_regression import STUDY,load,save,digest

def run(root):
    _,model=current_table(root);g,solids=geometry(W/MODEL);records=[];missing=[];seen=set()
    for number in (16,17,18):
        base=root/STUDY/('612_round'+str(number))
        for file in sorted(base.glob('*/metrics/*/metrics.json')):
            m=load(file);tag=m['tag']
            if tag in seen:continue
            seen.add(tag);physical=file.parent/(tag+'_physical.npz')
            if not physical.exists():physical=base/'floor'/tag/(tag+'_physical.npz')
            events=(m.get('S5_native_stop_replay') or {}).get('events',[])
            if not events:continue
            if not physical.exists():missing.append(dict(tag=tag,events=len(events),reason='Original physical stream unavailable'));continue
            with np.load(physical) as z:t,q=z['t_ns'],z['q']
            for event in events:
                n=event['native'];source=n.get('joint_stamp_ns');end=event.get('end_ns')
                if source is None or end is None or len(n.get('used_q',[]))!=7 or len(n.get('used_dq',[]))!=7:
                    missing.append(dict(tag=tag,decision_ns=n.get('decision_ros_ns',n.get('stamp_ns')),reason='Native source or ending receipt unavailable'));continue
                ix=np.flatnonzero((t>=source)&(t<=end))
                if not len(ix):missing.append(dict(tag=tag,source_ns=source,reason='No physical states in owned interval'));continue
                names=list(model['links']);poses=g.poses(names,np.vstack((np.array(n['used_q'])[None],q[ix])))
                for l in names:
                    T=poses[l];v=float(abs(np.array(n['used_dq']))@np.array(model['links'][l]['lever_m']));b=int(np.searchsorted(NODES,v))
                    lo,hi=displacements(np.broadcast_to(T[0],T[1:].shape),T[1:],solids[l])
                    records.append(dict(round=number,tag=tag,decision_ns=n.get('decision_ros_ns',n.get('stamp_ns')),source_ns=source,
                        link=l,bin=b,speed_mps=v,lower_m=float(lo.max()),upper_m=float(hi.max()),settled=event.get('end_reason')=='settled',
                        end_reason=event.get('end_reason'),metric_sha256=digest(file),sample_interval_max_ns=int(np.diff(t[ix]).max()) if len(ix)>1 else 0,
                        scope='Available recorded source-header material sweep; replaced/censored intervals remain labelled. No unrecorded1ms physical states are invented.'))
    save(stage(root)/'r1/online_pool.json',dict(records=records,unresolved=missing,windows=len(seen),unique_mainline_table_unchanged=True));print('Online R1 pool',len(records),'components unresolved',len(missing),flush=True);return records
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);run(p.parse_args().workspace)

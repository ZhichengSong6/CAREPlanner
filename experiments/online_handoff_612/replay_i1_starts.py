"""Replay each historical stationary handoff with the updated full verifier and start monitor."""
import argparse
import os
import tempfile
from collections import Counter
from pathlib import Path

from audit_mount_envelope import replay
from brake_start_trials import MODEL,STUDY,read
from calibrate_tracking_envelope import save_json,sha
from replay_signed_intervals import execute_selector,historical
from slow_motion_attribution import archive_case
from verify_unified_contract import replay_window


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--workspace',type=Path,required=True)
    p.add_argument('--model',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--selector',type=Path,required=True);p.add_argument('--lookup',type=Path,required=True);a=p.parse_args()
    root=a.workspace;tag='c616f3empty1';stage=root/STUDY/'612_round7';case,_,_=archive_case(root,tag);urdf=case/'baseline/fixed/runtime'/MODEL
    env=dict(os.environ,CARE_TRACKING_ENVELOPE_FILE=str(stage.parent/'612_round5/e1/tracking_envelope.json'))
    owners={v['execution_stamp_ns'] for v in read(stage.parent/'612_round6/f3/c616f3empty1_stationary_releases.json')['rows']}
    monitors=replay_window(root,stage,a.model,a.lookup,env,tag,owners)
    with tempfile.TemporaryDirectory() as temp:
        folder=Path(temp);arch,records=historical(root,stage,folder,tag)
        req=folder/'req.json';save_json(req,dict(shape=list(map(int,replay.SHAPE)),origin=replay.LO.tolist(),res=float(replay.RES),
                      primitive=str(urdf),robot=str(urdf.with_name('Arm.urdf')),table=str(a.model),trials=records))
        stdout=execute_selector(a.selector,req,env).stdout
    verdicts={}
    for line in stdout.splitlines():
        if line.startswith('offline_decision '):
            _,ident,status,blocker,link,x,y,z,phase,raw,pred,reserve=line.split()
            verdicts[ident]=dict(status=status,blocker=blocker,link=link,cell=None if link=='none' else [int(x),int(y),int(z)],
                            time_s=float(phase),raw_lower_m=float(raw) if link!='none' else None,
                            predicted_lower_m=float(pred) if link!='none' else None,reserve_m=float(reserve) if link!='none' else None)
    old={v['id']:v['status'] for v in read(stage/'g2'/f'{tag}_full_selector_replay.json')['decisions']}
    output=[]
    if arch!=monitors['archive_sha256'] or len(records)!=43 or len(verdicts)!=43:raise ValueError('Missing original handoffs')
    for r,monitor in zip(records,monitors['records']):
        ident=r['id'];v=verdicts[ident]
        if (not ident.endswith('_'+str(monitor['owner'])) or r['joint_ns']!=monitor['measured_stamp_ns'] or
                r['map_ns']!=monitor['grid_stamp_ns']):raise ValueError('Signed/monitor identities differ')
        output.append(dict(id=ident,owner=monitor['owner'],map_ns=r['map_ns'],joint_ns=r['joint_ns'],decision_ns=r['now_ns'],
                           grid_sha256=Path(r['grid']).stem,max_abs_velocity_rad_s=monitor['max_measured_dq'],knots=len(r['knots']),
                           original_selector=old[ident],corrected_selector=v,corrected_monitor=monitor['physical_monitor']))
    counts=Counter((x['corrected_selector']['status'],x['corrected_monitor']['status']) for x in output)
    save_json(a.output,dict(tag=tag,archive_sha256=arch,table_sha256=sha(a.model),selector_binary_sha256=sha(a.selector),
        lookup_binary_sha256=sha(a.lookup),counts={' / '.join(k):v for k,v in counts.items()},
        signed_then_unstartable=sum(v for (s,m),v in counts.items() if s=='pass' and m!='pass'),
        scope='Full continuous production certifyUnifiedPath, then the same unphased unifiedFrame used by measuredIssuedFrame in the tracker. Exact historical measured and grid timestamps for each archived pre-brake decision; no simulation or new physical execution.',records=output))
    print(counts,flush=True)


if __name__=='__main__':main()

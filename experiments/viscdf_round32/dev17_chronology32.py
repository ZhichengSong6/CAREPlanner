"""Identity-bound chronology of the retained F1prime dev17 window."""
import io,zipfile
import numpy as np
from common32 import OUT,R31,sha,save
from core_evidence30 import Core
from command_proof import WIRE


def run():
    tag='c641pf1g17029e1';c=Core.__new__(Core);c.tag=tag
    c.path=R31/'paper_windows/round31'/(tag+'.zip');c.z=zipfile.ZipFile(c.path)
    result=c.json('window/result.json');lo=result['clock']['arm_clock_ns'];hi=result['clock']['cutoff_ros_ns']
    with np.load(io.BytesIO(c.read('window/physical_distances.npz'))) as z:
        t=z['t_ns'].copy();dist=z['distance_signed_m'].copy();cell=z['cell'].copy();link=z['link'].copy()
    live=np.flatnonzero((t>=lo)&(t<=hi));low=live[dist[live]<.01]
    first=int(low[0]);minimum=int(live[np.argmin(dist[live])]);stamp=int(t[first])
    commands=np.concatenate([np.frombuffer(c.read(n),WIRE) for n in c.z.namelist() if n.startswith('window/command_audit/commands_') and n.endswith('.bin')])
    tracker=commands[(commands['stage']==2)&(commands['sim']>=lo)&(commands['sim']<=stamp)]
    tracker=tracker[np.argsort(tracker['begin'],kind='stable')];owner=int(tracker[-1]['owner'])
    nominal=tracker[(tracker['owner']==owner)&(tracker['kind']==1)]
    brake=tracker[(tracker['owner']==owner)&(tracker['kind']==2)]
    commits=[dict(published_ns=ts,fields=f) for ts,f,_ in c.messages('native/candidate_admission_status.csv',lo,stamp) if f.get('admission_stage')=='terminal' and f.get('committed')=='1' and f.get('execution_stamp_ns')==str(owner)]
    identities={f['audit_trajectory_stamp_ns']:f for _,f,_ in c.messages('native/execution_audit_identity.csv',lo,stamp)}
    audits=[dict(published_ns=ts,fields=f) for ts,f,_ in c.messages('native/execution_vbc_summary.csv',lo,stamp) if identities.get(f.get('trajectory_stamp_ns'),{}).get('execution_stamp_ns')==str(owner)]
    stops=[dict(published_ns=ts,fields=f) for ts,f,_ in c.messages('native/tracker_summary.csv',lo,hi) if f.get('execution_stamp_ns')==str(owner) and (f.get('execution_aborted')=='1' or 'hold' in f.get('source',''))]
    data=dict(tag=tag,core_sha256=sha(c.path),arm_ns=lo,first_below10_ns=stamp,first_below10_s=(stamp-lo)/1e9,
        first_distance_mm=float(dist[first]*1000),minimum_mm=float(dist[minimum]*1000),minimum_s=(int(t[minimum])-lo)/1e9,
        minimum_cell=int(cell[minimum]),minimum_link=int(link[minimum]),execution_owner=owner,
        commit_identity=commits,last_execution_VBC=audits[-1] if audits else None,
        last_original_command_ns=int(nominal[-1]['sim']) if len(nominal) else None,
        first_brake_command_ns=int(brake[0]['sim']) if len(brake) else None,native_stop_events=stops[:5],
        commands_by_kind_before_crossing={str(int(k)):int(np.count_nonzero(tracker['kind']==k)) for k in np.unique(tracker['kind'])},
        uncertainty='Chronology alone does not distinguish tracking error, state age and map reclassification. Execution-consumed map identity must be present before claiming one unique physical cause.',
        no_braking_model_enabled=True,measured_h5_violated=bool(dist[minimum]<.005))
    save(OUT/'P3/dev17_chronology.json',data);c.close()
    print('DEV17_CHRONOLOGY',data['minimum_mm'],data['first_below10_s'],data['first_brake_command_ns'],flush=True)


if __name__=='__main__':run()

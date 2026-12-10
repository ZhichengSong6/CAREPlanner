"""Identity-bound chronology of the retained F1prime dev17 window."""
import io,zipfile
import numpy as np
from common32 import OUT,R31,sha,save
from core_evidence30 import Core
from command_proof import WIRE


def run(extended=False):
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
    if extended:
        full=commands[(commands['stage']==2)&(commands['owner']==owner)&(commands['sim']>=lo)&(commands['sim']<=hi)]
        full=full[np.argsort(full['begin'],kind='stable')]
        brake_full=full[full['kind']==2]
        data['first_brake_command_for_owner_ns']=int(brake_full[0]['sim']) if len(brake_full) else None
        data['brake_after_crossing_ms']=None if not len(brake_full) else (int(brake_full[0]['sim'])-stamp)/1e6
        data['execution_VBC_around_crossing']=[dict(published_ns=ts,fields=f) for ts,f,_ in c.messages('native/execution_vbc_summary.csv',stamp-100000000,stamp+200000000)]
        data['tracker_events_around_crossing']=[dict(published_ns=ts,fields=f) for ts,f,_ in c.messages('native/tracker_summary.csv',stamp-50000000,stamp+200000000)]
        sample_ids=[int(np.searchsorted(t,ns)) for ns in range(stamp-50000000,stamp+200000001,5000000)]
        data['physical_samples_5ms']=[dict(t_ns=int(t[i]),d_mm=float(dist[i]*1000),cell=int(cell[i]),link=int(link[i])) for i in sample_ids if i<len(t)]
        data['first_ms_below8']=next((int(t[i]) for i in live if dist[i]<.008),None)
        data['interpretation']='Recorded physical geometry first falls below10mm while original owner commands are still emitted. The later brake/STOPPING chronology is reported separately; this is not a5mm safety violation and is not a measured braking bound.'
    destination=OUT/'P3'/('dev17_chronology_extended.json' if extended else 'dev17_chronology.json')
    if destination.exists():raise RuntimeError('Retain original chronology, no overwrite')
    save(destination,data);c.close()
    print('DEV17_CHRONOLOGY',data['minimum_mm'],data['first_below10_s'],data['first_brake_command_ns'],flush=True)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--extended',action='store_true');a=p.parse_args();run(a.extended)

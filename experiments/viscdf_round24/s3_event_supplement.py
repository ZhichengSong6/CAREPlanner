"""Independently read shared-latch events at every output level, including5.

Completed episodes may share a trace after certified local recovery. Each slice
ends at that trial's last retained producer interval, never at a future trial.
This supplements, rather than replaces, actual emitter and sticky-word proofs.
"""
import json
import numpy as np
from round24_common import *
from physical_archives import source
EVENT=np.dtype([('sequence','<u8'),('mono','<u8'),('sim','<u8'),('stage','<u8'),('kind','<u8'),('latched','<u8'),('owner','<u8'),('latch_mono','<u8'),('velocity','<f8',7)])

def run():
    folder=OUT/'P3/S3';rows=[];streams={};delay=[]
    for p in sorted((folder/'trials').glob('*.json')):
        r=json.loads(p.read_text());audit=Path(r.get('source_actor_audit_directory',str(Path(r['trial'])/'audit')))
        initial=int(audit.parent.name);env=json.loads((Path(r['session'])/('%04d_monitor_environment.json'%initial)).read_text())
        original=Path(env['CARE_STOP_LATCH_FILE']+'.events.bin')
        if str(original)not in streams:
            f=source(original);size=f.stat().st_size
            if size%EVENT.itemsize:raise RuntimeError('Incomplete shared-latch trace')
            streams[str(original)]=(np.fromfile(str(f),EVENT),sha(f))
        all_events,identity=streams[str(original)]
        with np.load(Path(r['trial'])/'emitters.npz')as z:outputs=z['rows']
        brake=outputs[(outputs['end']>=r['decision_words'][4])&(outputs['kind']==2)]
        limiter=brake[brake['stage']==3]
        if not len(limiter):raise RuntimeError('No actual limiter brake publication')
        hardware=brake[(brake['stage']==7)&(brake['begin']>=int(limiter['end'].min()))]
        if not len(hardware):raise RuntimeError('No limiter-derived actual writeSim')
        first=hardware[np.argmin(hardware['end'])];latency_ns=int(first['sim'])-r['decision_ns'];delay.append(latency_ns)
        if latency_ns+10_000_000>21_000_000:raise RuntimeError('Final physical chain exceeds frozen21ms including next check')
        # Word7 is the exact shared event sequence sampled under the same
        # output mutex at physical-rest completion. A producer timestamp can
        # precede its corresponding latch event by microseconds; do not use it
        # to silently truncate that final event or include a future recovery.
        events=all_events[(all_events['mono']>=r['decision_words'][4])&(all_events['sequence']<=r['final_words'][7])]
        end=int(events['mono'].max())if len(events)else 0
        if not len(events):raise RuntimeError('Missing actual all-tier stop interval')
        old=events[(events['kind']==1)&np.isin(events['stage'],[2,3,4,5,6,7])]
        if len(old)or r['final_words'][24]:raise RuntimeError('Original output in shared-latch proof including the committer')
        dest=folder/'event_supplement'/('%04d.npz'%r['index']);dest.parent.mkdir(exist_ok=True);np.savez_compressed(dest,events=events)
        rows.append(dict(index=r['index'],source_result_sha256=sha(p),source_latch_trace=str(original),source_trace_sha256=identity,slice_sha256=sha(dest),predicate_mono_ns=r['decision_words'][4],end_mono_ns=end,
            original_after_predicate=0,stages=sorted(map(int,np.unique(events['stage']))),suppressed_committer_outputs=int(np.count_nonzero((events['stage']==5)&(events['kind']==4))),decision_to_limiter_derived_writeSim_ns=latency_ns))
    result=dict(qualified=bool(rows),trials=len(rows),original_outputs_including_committer=0,final_build_sha256=sha(OUT/'P3/final_build.json'),rows=rows,limiter_derived_writeSim_delay_sim_ms=dict(p50=float(np.percentile(delay,50))/1e6,p99=float(np.percentile(delay,99))/1e6,max=float(max(delay))/1e6),frozen21ms_includes_next10ms_all_trials=True,scope='Actual shared-latch trace, same output mutex; includes stage5 committer suppression and all downstream tiers. Separate emitted-command streams and irreversible sticky violation counter also pass.')
    save(folder/'shared_latch_event_proof.json',result);print('S3 actual all-tier event supplement',len(rows),'originals0',flush=True)

if __name__=='__main__':
    with allocation('Offline closed-session S3 shared-latch trace proof'):run()

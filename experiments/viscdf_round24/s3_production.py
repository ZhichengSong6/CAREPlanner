"""Actual stock-chain stop injections; only one frozen build may be pooled.

Trajectories use already-native-qualified V3 fixtures. No native hold/timer is
suppressed. Queue cases bind an earlier emitted successor to its actual tracker
callback entry; smoothing cases require the native smooth_handoff request phase.
Boundary counts use the actual limiter producer's simulation callback clock;
monotonic distances are reported separately rather than silently conflated.
"""
import argparse,copy,json,os,shutil,sys,time
from pathlib import Path
import numpy as np
from round24_common import *
sys.path.append(str(WORKTREE/'experiments/viscdf_round23'))
from command_proof import WIRE

class Emitters:
    def __init__(self,root):self.root=root;self.offset={};self.rows=[];self.paths=[]
    def refresh(self,pids):self.paths=[p for p in self.root.glob('*.bin')if int(p.stem.rsplit('_',1)[-1])in pids]
    def read(self):
        for p in self.paths:
            at=self.offset.get(p,0);size=p.stat().st_size;end=size//WIRE.itemsize*WIRE.itemsize
            if end<at:raise RuntimeError('Emitter truncated')
            if end>at:
                with p.open('rb')as f:f.seek(at);body=f.read(end-at)
                if len(body)!=end-at:raise RuntimeError('Emitter changed during read')
                self.rows.extend(np.frombuffer(body,WIRE).copy());self.offset[p]=end
        return np.asarray(self.rows,dtype=WIRE)

def make_message(fixture):
    import rospy
    from trajectory_msgs.msg import JointTrajectory,JointTrajectoryPoint
    m=JointTrajectory();m.header.stamp=rospy.Time.now();m.joint_names=JOINTS
    for k in fixture['knots']:
        p=JointTrajectoryPoint();p.positions=k['q'];p.velocities=k['v'];n=k['t_ns'];p.time_from_start=rospy.Duration(n//1_000_000_000,n%1_000_000_000);m.points.append(p)
    return m

def percentile(values):
    return dict(p50=float(np.percentile(values,50)),p99=float(np.percentile(values,99)),max=float(max(values)))if values else None

def run(limit,hot=False,production_smoothing=False):
    import rospy
    from stock_bench_session import StockBench
    from shared_stop_latch import SharedStopLatch
    import command_audit,tb2_epoch
    final=OUT/'P3/final_build.json';fingerprint=sha(final);rows=[]
    fixtures=json.loads((OUT/'TB2/V3/design.json').read_text())['rows']
    fixtures=[r for r in fixtures if .01<=max(abs(v)for k in r['knots']for v in k['v'])<=.25 and json.loads((OUT/'TB2/V3/features'/('%04d.json'%r['index'])).read_text())['speed_mps']>=.02]
    if not fixtures:raise RuntimeError('No qualified low-speed nonzero physical fixtures')
    folder=OUT/'P3/S3';folder.mkdir(exist_ok=True)
    prior=list(folder.glob('trials/*.json'))
    for p in sorted(prior):
        r=json.loads(p.read_text())
        if r['final_build_sha256']!=fingerprint:raise RuntimeError('Never pool S3 across final builds')
        if 'original_after_decision'not in r:
            with np.load(Path(r['trial'])/'emitters.npz')as z:a=z['rows'].copy()
            selected=a[(a['end']>=r['decision_words'][4])&np.isin(a['stage'],[2,3,4,6,7])]
            original=int(np.count_nonzero(selected['kind']==1));unknown=int(np.count_nonzero(selected['kind']==8))
            if original or unknown:raise RuntimeError('Prior S3 actual predicate-to-latch interval failed')
            before=sha(p);archive=folder/'decision_interval_originals'/(before+'.json');archive.parent.mkdir(exist_ok=True)
            if not archive.exists():shutil.copy2(p,archive)
            if sha(archive)!=before:raise RuntimeError('Original S3 measurement supplement archive differs')
            r.update(original_after_decision=original,unresolved_after_decision=unknown,decision_interval_supplement=dict(original_result_sha256=before,source_emitter_sha256=sha(Path(r['trial'])/'emitters.npz')));save(p,r)
        rows.append(r)
    with StockBench('S3')as bench:
        reader=Emitters(bench.folder/'command_audit')
        for index in range(len(rows),limit):
            fixture=fixtures[index%len(fixtures)]
            reuse=hot and hasattr(bench,'active_index')
            trial=bench.continue_trial(index,fixture['q0'])if reuse else bench.start_trial(index if index else 0,fixture['q0'],s2=True,s4=True)
            actual_smoothing_requested=production_smoothing and index%3==1
            smoothing=None
            if actual_smoothing_requested:
                from prepare_smoothing_actor import prepare as prepare_smoothing
                smoothing_pub,smoothing_root,smoothing_pid=prepare_smoothing(bench)
            reader.refresh({bench.identity['gazebo_pid'],bench.tracker_pid,bench.limiter_pid,os.getpid()});reader.read();reader.rows=[]
            baseline_smooth=int(bench.samples.tracker.get('smooth_replan_request_count',0));start=rospy.Time.now().to_nsec()
            latch=SharedStopLatch(str(bench.active),force=True)
            try:
                from s2_fixture_io import publish_fixture
                owner=publish_fixture(bench,trial,fixture,'native_qualified_V3_bench_fixture')
                setup_recovery=bench.last_fixture_setup_recovery
                bench.samples.wait(lambda:max(abs(np.asarray(bench.samples.latest['joint'][8:15])))>=.001,15,'Actual nonzero stock motion before S3 stimulus')
                smooth_requested=index%3==1
                if smooth_requested and not actual_smoothing_requested:
                    bench.samples.wait(lambda:int(bench.samples.tracker.get('smooth_replan_request_count',0))>baseline_smooth and bench.samples.tracker.get('execution_state')=='EXECUTING',10,'native smooth-handoff request interval')
                else:
                    target=rospy.Time.now().to_nsec()+40_000_000
                    bench.samples.wait(lambda:rospy.Time.now().to_nsec()>=target,10,'active S3 fixture interval')
                if actual_smoothing_requested:
                    packet=make_message(fixture)
                    offset=np.asarray(bench.samples.latest['joint'][1:8])-np.asarray(fixture['q0']);offset[0]+=.002
                    for point in packet.points:point.positions=(np.asarray(point.positions)+offset).tolist()
                    stamp=packet.header.stamp.to_nsec();path=smoothing_root/str(stamp)
                    smoothing_pub.publish(packet)
                    bench.samples.wait(lambda:(path/'entered.json').exists()or(path/'failure.json').exists(),10,'Actual frozen measured-origin smoothing entered')
                    if(path/'failure.json').exists():raise RuntimeError((path/'failure.json').read_text())
                    smoothing=dict(path=str(path),actor_pid=smoothing_pid,entry=json.loads((path/'entered.json').read_text()),input_owner=stamp)
                queued_requested=index%3==2;successor=None
                # Observe a new real callback boundary before taking the same
                # output mutex. Exact phase membership is decided only later.
                previous=reader.read();entries=previous[(previous['stage']==17)&(previous['pid']==bench.limiter_pid)];old_boundary=int(entries['begin'].max())if len(entries)else 0
                deadline=time.monotonic()+.3
                while time.monotonic()<deadline:
                    a=reader.read();fresh=a[(a['stage']==17)&(a['pid']==bench.limiter_pid)&(a['begin']>old_boundary)]
                    if len(fresh):break
                    time.sleep(.0001)
                with latch.guard()as stop:
                    if stop.latched:raise RuntimeError('Independent monitor stopped before S3 injection; not a valid injected trial')
                    if queued_requested:
                        queued=make_message(fixture)
                        ns=max(owner+1,rospy.Time.now().to_nsec()+1);queued.header.stamp=rospy.Time(ns//1_000_000_000,ns%1_000_000_000)
                        before=time.monotonic_ns();bench.committed.publish(queued);tb2_epoch.authorize_published(queued,'queued_native_qualified_V3_fixture',ns)
                        successor=dict(owner=ns,published_begin_mono_ns=before,published_end_mono_ns=time.monotonic_ns())
                        deadline=time.monotonic()+.2
                        while time.monotonic()<deadline:
                            entries=reader.read();bound=entries[(entries['stage']==16)&(entries['owner']==ns)]
                            if len(bound):break
                            time.sleep(.0002)
                    decision=rospy.Time.now().to_nsec();began=command_audit.begin();stop.trip_if_below(.004,.005,decision,owner);words=list(stop.words)
                    command_audit.record(began,decision,9,4,owner,[0.]*7)
                bench.negative.publish('execution_stamp_ns='+str(owner))
                if smoothing:save(Path(smoothing['path'])/'release.json',dict(decision_mono_ns=words[4],latch_mono_ns=words[5],predicate_sim_ns=decision))
                bench.samples.wait(lambda:max(abs(np.asarray(bench.samples.latest['joint'][8:15])))<.0005,15,'S3 actual physical rest')
                target=rospy.Time.now().to_nsec()+150_000_000;bench.samples.wait(lambda:rospy.Time.now().to_nsec()>=target,12,'S3 physical rest dwell')
                with latch.guard()as stop:after=list(stop.words)
                reader.refresh({bench.identity['gazebo_pid'],bench.tracker_pid,bench.limiter_pid,os.getpid()});all_rows=reader.read();np.savez_compressed(trial/'emitters.npz',rows=all_rows);a=all_rows[(all_rows['sim']>=start)&(all_rows['end']>=words[4])]
                outputs=a[np.isin(a['stage'],[2,3,4,6,7])];original=outputs[outputs['kind']==1]
                unresolved=outputs[outputs['kind']==8]
                if after[24] or len(original) or len(unresolved):raise RuntimeError('S3 original/unresolved output after latch')
                latency={}
                for stage,name in [(2,'tracker'),(3,'limiter'),(4,'stock'),(7,'writeSim')]:
                    selected=a[(a['stage']==stage)&(a['kind']==2)]
                    if not len(selected):raise RuntimeError('Missing actual brake producer '+name)
                    latency[name]=(int(selected['end'].min())-words[5])/1e6
                boundaries=all_rows[(all_rows['stage']==17)&(all_rows['pid']==bench.limiter_pid)]
                phase_sim_ms=float(np.min(abs(boundaries['sim'].astype(np.int64)-decision)))/1e6 if len(boundaries)else None
                phase_wall_ms=float(np.min(abs(boundaries['begin'].astype(np.int64)-words[4])))/1e6 if len(boundaries)else None
                smooth_actual=int(bench.samples.tracker.get('smooth_replan_request_count',0))>baseline_smooth and smooth_requested
                queued_actual=False
                if successor:
                    entered=all_rows[(all_rows['stage']==16)&(all_rows['owner']==successor['owner'])]
                    queued_actual=bool(len(entered) and successor['published_end_mono_ns']<=words[4] and int(entered['begin'].min())<=words[4])
                    successor['consumer_entries']=[dict(begin=int(x['begin']),end=int(x['end']),sim=int(x['sim']))for x in entered]
                if successor and not len(entered):raise RuntimeError('Successor consumer entry not bound')
                smoothing_verified=False
                if smoothing:
                    path=Path(smoothing['path'])
                    bench.samples.wait(lambda:(path/'result.json').exists()or(path/'failure.json').exists(),10,'Frozen smoother publish guard completes after stop')
                    if(path/'failure.json').exists():raise RuntimeError((path/'failure.json').read_text())
                    outcome=json.loads((path/'result.json').read_text());entry=smoothing['entry']
                    smoothing_verified=(entry['entered_mono_ns']<=words[4]<=outcome['returned_mono_ns']and entry['actual_enabled']and entry['native_timer_present']and outcome['diag']['applied']==1 and outcome['old_candidate_not_published']and outcome['latch_words'][2]==1 and outcome['latch_words'][24]==0 and smoothing['input_owner']<=words[6])
                    smoothing.update(result=outcome,result_sha256=sha(path/'result.json'))
                    if not smoothing_verified:raise RuntimeError('Actual smoothing phase or old-candidate suppression not proved')
                r=dict(index=index,session=str(bench.folder),trial=str(trial),fixture_V3_index=fixture['index'],final_build_sha256=fingerprint,controller_fingerprint=bench.identity['actual_fingerprint'],
                    setup_local_recovery=setup_recovery,decision_ns=decision,decision_to_latch_ms=(words[5]-words[4])/1e6,latch_to_first_brake_ms=latency,decision_words=words,final_words=after,original_after_latch=0,unresolved_after_latch=0,original_after_decision=0,unresolved_after_decision=0,
                    boundary_distance_sim_ms=phase_sim_ms,boundary_distance_monotonic_ms=phase_wall_ms,boundary=phase_sim_ms is not None and phase_sim_ms<=.5,
                    smooth=smooth_actual,smooth_criterion='Native smooth_handoff request counter increased while the active fixture was executing; frozen replan lead/min-phase parameters unchanged',queued=queued_actual,successor=successor,
                    emitter_slice_sha256=sha(trial/'emitters.npz'),endpoint_source='Conservative publication-interval upper endpoint, not callback-receive time',physical_rest=True)
                r.update(hot_actor_reuse=reuse,source_actor_audit_directory=str(bench.actor_audit),production_smoothing_verified=smoothing_verified,smoothing_evidence=smoothing)
                preceding=all_rows[(all_rows['end']<words[4])&(all_rows['kind']==1)&np.isin(all_rows['stage'],[2,3,4,6,7])]
                r['actual_original_before_predicate_max_abs_velocity_rad_s']=float(np.max(abs(preceding['v'])))if len(preceding)else None
                r['stimulus_protocol']='actual_nonzero_stock_motion_before_injection_v2'
                save(folder/'trials'/('%04d.json'%index),r);rows.append(r)
                print('S3 actual',index+1,'/',limit,'boundary',sum(x['boundary']for x in rows),'actual_smoothing',sum(x.get('production_smoothing_verified')is True for x in rows),'request_proxy',sum(x['smooth']for x in rows),'queued',sum(x['queued']for x in rows),flush=True)
            finally:latch.close()
    counts={k:sum(r[k]for r in rows)for k in ('boundary','queued')}
    counts['native_handoff_request_proxy']=sum(r['smooth']for r in rows)
    counts['smooth']=sum(r.get('production_smoothing_verified')is True for r in rows)
    passed=len(rows)>=1000 and all(counts[k]>=100 for k in ('boundary','smooth','queued'))
    result=dict(qualified=passed,trials=len(rows),counts=counts,original_outputs=sum(r['original_after_latch']for r in rows),final_build_sha256=fingerprint,
        latency_ms={'decision_to_latch':percentile([r['decision_to_latch_ms']for r in rows]),**{k:percentile([r['latch_to_first_brake_ms'][k]for r in rows])for k in ('tracker','limiter','stock','writeSim')}},rows=rows,
        boundary_simulation_clock_used=True,monotonic_phase_also_reported=True,smoothing_scope='Only production_smoothing_verified contributes to the required smoothing count. Earlier native smooth-handoff request intervals remain separately reported proxy evidence.')
    save(folder/'result.json',result)
    if passed:save(OUT/'qualification/S3.json',dict(qualified=True,final_build_sha256=fingerprint,result_sha256=sha(folder/'result.json')))
    print('S3 frozen actual build qualified',passed,counts,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--limit',type=int,default=1000);p.add_argument('--hot',action='store_true');p.add_argument('--smoothing',action='store_true');a=p.parse_args()
    final=json.loads((OUT/'P3/final_build.json').read_text());sys.path.insert(0,str(Path(final['actors']['limiter']['file']).parent))
    with allocation('S3 actual stock-chain injections on one frozen build'):run(a.limit,a.hot,a.smoothing)

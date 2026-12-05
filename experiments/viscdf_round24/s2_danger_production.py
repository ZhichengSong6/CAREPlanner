"""UNKNOWN-danger injections in the actual frozen stock production chain.

Only stimulus construction pauses physics; publication, predicate and stopping
run after unpause. Validity is determined from actual1ms stopping material,
independently of whether the monitor triggered. All attempts are retained.
"""
import argparse,json,sys,time
import numpy as np
from round24_common import *
sys.path.append(str(WORKTREE/'experiments/viscdf_round23'))

def run(attempts):
    import rospy
    from std_srvs.srv import Empty
    from stock_bench_session import StockBench
    from shared_stop_latch import SharedStopLatch
    from s2_geometry import Geometry
    from s2_fixture_io import Predictor,actual_input,publish_fixture,settle,physical,monitor_rows,is_true
    from s3_production import Emitters
    geometry=Geometry();model=Predictor();folder=OUT/'P3/S2/danger';folder.mkdir(parents=True,exist_ok=True)
    fixtures=json.loads((OUT/'TB2/V3/design.json').read_text())['rows'];fixtures=[r for r in fixtures if r['requested_peak_material_speed_mps']>=1.]
    existing=[json.loads(p.read_text())for p in sorted((folder/'trials').glob('*.json'))];fingerprint=sha(OUT/'P3/final_build.json')
    if any(r['final_build_sha256']!=fingerprint for r in existing):raise RuntimeError('Never pool S2 physical builds')
    rows=list(existing)
    with StockBench('S2_danger')as bench:
        pause=rospy.ServiceProxy('/gazebo/pause_physics',Empty);unpause=rospy.ServiceProxy('/gazebo/unpause_physics',Empty)
        emitters=Emitters(bench.folder/'command_audit')
        for index in range(len(rows),attempts):
            fixture=fixtures[index%len(fixtures)];trial=bench.start_trial(index,fixture['q0'],s2=True,s4=True)
            actors={bench.identity['gazebo_pid'],bench.tracker_pid,bench.limiter_pid,bench.actors[-1].pid,os.getpid()};emitters.refresh(actors);emitters.read();emitters.rows=[]
            owner=publish_fixture(bench,trial,fixture)
            target=owner+fixture['trigger_phase_ns'];bench.samples.wait(lambda:rospy.Time.now().to_nsec()>=target,30,'S2 high-speed stimulus phase')
            paused=False;selected=None;error=None
            try:
                pause();paused=True;time.sleep(.03)
                state,decision,history=actual_input(bench,trial);forecast=model.predict(state,decision,history)
                q=forecast['path']['q'];proposal=q[::10];ids=geometry.candidates(proposal,.005)
                current=geometry.gaps(np.asarray(state[1:8])[None],geometry.points[ids]).min(axis=(0,2))
                future=geometry.gaps(proposal,geometry.points[ids]).min(axis=(0,2))
                eligible=np.flatnonzero((current>=.04)&(future<=.002))
                if len(eligible):
                    k=int(eligible[np.argmin(future[eligible]-.2*current[eligible])]);cell=int(ids[k]);selected=dict(cell=cell,point_m=geometry.points[cell].tolist(),current_gap_m=float(current[k]),predicted_sampled_gap_m=float(future[k]),actual_input=dict(state=state,decision_ns=decision,history=history.tolist()),required_m=forecast['required_m'].tolist())
            except RuntimeError as exc:error=str(exc)
            finally:
                if paused:unpause()
            unpaused_mono=time.monotonic_ns();injection=None;observed_trigger=False
            if selected is not None:
                injection=bench.inject(selected['cell']);deadline=time.monotonic()+10
                latch=SharedStopLatch(str(bench.active),force=True)
                try:
                    while time.monotonic()<deadline:
                        bench.samples.contact_check()
                        with latch.guard()as stop:latched=stop.latched
                        if latched:break
                        time.sleep(.002)
                finally:latch.close()
            words=settle(bench,owner,cleanup=True);end=rospy.Time.now().to_nsec();valid=False;signed=None;distance=None;actual_min_link=None;trigger_rows=[]
            emitters.refresh(actors);emitted=emitters.read();np.savez_compressed(trial/'emitters.npz',rows=emitted)
            later=emitted[(emitted['end']>=words[4])&np.isin(emitted['stage'],[2,3,4,6,7])]
            original=int(np.count_nonzero(later['kind']==1));unresolved=int(np.count_nonzero(later['kind']==8))
            if words[24]or original or unresolved:raise RuntimeError('Actual S2 production chain emitted original/unresolved output after the predicate')
            if injection is not None:
                trace=physical(bench,injection['stamp_ns'],end);poses=trace['state'].reshape(-1,14)[:,:7];gaps=geometry.gaps(poses,np.array(selected['point_m'])[None])[:,0,:]
                position=np.unravel_index(int(np.argmin(gaps)),gaps.shape);signed=float(gaps[position]);distance=max(0.,signed);actual_min_link=LINKS[position[1]];valid=0<=distance<.005
                np.savez_compressed(trial/'actual_stop.npz',physics=trace)
                for row in monitor_rows(trial):
                    if int(row.get('map_version',-1))<injection['version']:continue
                    if not is_true(row.get('safe'))and row.get('prediction_m')is not None and np.isfinite(float(row['prediction_m']))and float(row['prediction_m'])<.005:trigger_rows.append(row)
                observed_trigger=bool(trigger_rows)
            row=dict(index=index,fixture_V3_index=fixture['index'],session=str(bench.folder),trial=str(trial),final_build_sha256=fingerprint,controller_fingerprint=bench.identity['actual_fingerprint'],
                selected=selected,construction_error=error,injection=injection,setup_unpaused_mono_ns=unpaused_mono,actual_signed_min_m=signed,actual_distance_m=distance,actual_min_link=actual_min_link,valid_danger_stimulus=valid,monitor_geometric_trigger=observed_trigger,trigger_rows=trigger_rows,final_words=words,
                stop_predicate_unpaused=words[4]>=unpaused_mono,original_after_decision=original,unresolved_after_decision=unresolved,emitter_slice_sha256=sha(trial/'emitters.npz'),deliberate_unknown_injection_not_task_window=True,actual_stop_sha256=sha(trial/'actual_stop.npz')if(trial/'actual_stop.npz').exists()else None)
            save(folder/'trials'/('%04d.json'%index),row);rows.append(row)
            print('S2 actual danger attempt',index+1,'valid',sum(r['valid_danger_stimulus']for r in rows),'detected',sum(r['valid_danger_stimulus']and r['monitor_geometric_trigger']for r in rows),flush=True)
            if valid and not observed_trigger:raise RuntimeError('A valid actual danger injection did not trigger the production M prediction')
            if valid and not row['stop_predicate_unpaused']:raise RuntimeError('Danger predicate occurred during paused setup, not production stopping')
    valid=[r for r in rows if r['valid_danger_stimulus']];passed=bool(valid)and all(r['monitor_geometric_trigger']for r in valid)
    result=dict(qualified=passed,attempts=len(rows),valid=len(valid),detected=sum(r['monitor_geometric_trigger']for r in valid),rows=rows,final_build_sha256=fingerprint,
        scope='Actual tracker/100Hz limiter/stock/writeSim and frozen M monitor. UNKNOWN stimulus validity uses actual1ms stopping material, independent of acceptance. Pausing is setup-only; injection and stop are unpaused. These deliberate private UNKNOWN tests are never task-window safety results.')
    save(folder/'result.json',result)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--attempts',type=int,default=80);a=p.parse_args()
    final=json.loads((OUT/'P3/final_build.json').read_text());sys.path.insert(0,str(Path(final['actors']['limiter']['file']).parent))
    with allocation('S2 actual production UNKNOWN danger injections'):run(a.attempts)

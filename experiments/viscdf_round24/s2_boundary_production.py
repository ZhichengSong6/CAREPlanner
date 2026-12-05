"""Independent UNKNOWN boundary stimuli through the frozen physical chain.

All attempted stimuli survive. Neither construction nor eligibility consults
monitor acceptance. Eligibility is recomputed against the first actual query
inputs, including all tied earliest queries, rather than a convenient later one.
Physical material-error scoring is a separate closed-session offline operation.
"""
import argparse,json,os,sys,time
import numpy as np
from round24_common import *
sys.path.append(str(WORKTREE/'experiments/viscdf_round23'))

def run(attempts,hot=False):
    import rospy
    from std_srvs.srv import Empty
    from shared_stop_latch import SharedStopLatch
    from stock_bench_session import StockBench
    from s2_geometry import Geometry
    from s2_fixture_io import Predictor,actual_input,publish_fixture,settle,measured_cleanup,physical,monitor_rows,is_true
    from s3_production import Emitters
    geometry=Geometry();model=Predictor();folder=OUT/'P3/S2/boundary';folder.mkdir(parents=True,exist_ok=True)
    fixtures=json.loads((OUT/'TB2/V3/design.json').read_text())['rows']
    # Do not replace the speed range with a thousand repeats at rest.
    fixtures=sorted(fixtures,key=lambda r:r['index'])
    rows=[json.loads(p.read_text())for p in sorted((folder/'trials').glob('*.json'))]
    fingerprint=sha(OUT/'P3/final_build.json')
    if any(r['final_build_sha256']!=fingerprint for r in rows):raise RuntimeError('Never pool physical S2 builds')
    with StockBench('S2_boundary')as bench:
        pause=rospy.ServiceProxy('/gazebo/pause_physics',Empty);unpause=rospy.ServiceProxy('/gazebo/unpause_physics',Empty)
        emitters=Emitters(bench.folder/'command_audit')
        for index in range(len(rows),attempts):
            fixture=fixtures[index%len(fixtures)]
            reused=hot and hasattr(bench,'active_index')and not Path(bench.env['CARE_GLOBAL_STOP_FILE']).exists()
            trial=bench.continue_trial(index,fixture['q0'])if reused else bench.start_trial(index,fixture['q0'],s2=True,s4=True)
            actors={bench.identity['gazebo_pid'],bench.tracker_pid,bench.limiter_pid,bench.actors[-1].pid,os.getpid()}
            emitters.refresh(actors);emitters.read();emitters.rows=[]
            owner=publish_fixture(bench,trial,fixture)
            # The middle of the constant-speed plateau avoids claiming an
            # acceleration-induced change of origin is a boundary false alarm.
            knots=fixture['knots'];peak=max(max(abs(v)for v in k['v'])for k in knots)
            steady=[k for k in knots if max(abs(v)for v in k['v'])>=peak*.999]
            target=owner+int((steady[0]['t_ns']+steady[-1]['t_ns'])//2)
            bench.samples.wait(lambda:rospy.Time.now().to_nsec()>=target,30,'S2 boundary plateau')
            paused=False;selected=None;error=None;construction=None
            try:
                pause();paused=True;time.sleep(.025)
                state,decision,history=actual_input(bench,trial);prediction=model.predict(state,decision,history)
                choices=geometry.boundary(prediction['path']['q'],prediction['required_m'])
                construction=dict(state=state,decision_ns=decision,history=history.tolist(),required_m=prediction['required_m'].tolist(),candidates=len(choices))
                if choices:
                    # Publication/receipt can move the first actual decision a
                    # few simulation ms. Prefer a geometrically stable center
                    # at both this origin and a hypothetical5ms held-command
                    # continuation. No monitor result is consulted here.
                    later=model.predict(state,decision+5_000_000,history)
                    points=np.asarray([r['point']for r in choices]);future=geometry.refined_sweep(later['path']['q'],points,later['required_m'])
                    stable=[]
                    for j,r in enumerate(choices):
                        r.update(proposal_future5ms_lower_ratio=float(future['lower_ratio'][j]),proposal_future5ms_upper_ratio=float(future['upper_ratio'][j]))
                        if r['lower_ratio']>=1. and r['upper_ratio']<=1.05 and future['lower_ratio'][j]>=1. and future['upper_ratio'][j]<=1.05:stable.append(r)
                    selected=min(stable or choices,key=lambda r:abs((r['proposal_future5ms_lower_ratio']+r['proposal_future5ms_upper_ratio'])/2-1.025))
            except RuntimeError as exc:error=str(exc)
            finally:
                if paused:unpause()
            unpaused=time.monotonic_ns();injection=None;cleanup_prediction=None;cleanup_input=None
            if selected is not None:
                injection=bench.inject(selected['cell'])
                # Test the FIRST actual query, then request cleanup immediately.
                # Continuing to move for12ms can correctly make a later stop
                # prediction unsafe; that is not a false alarm at the first
                # independently safe boundary origin.
                def first_received():
                    return any(int(r.get('map_version',-1))>=injection['version']and int(r.get('decision_ns',0))>=injection['stamp_ns']for r in monitor_rows(trial))
                bench.samples.wait(first_received,15,'First actual boundary monitor query completed')
            # Record a fresh measured-origin prediction before the explicit
            # cleanup stop. It is used for independent material containment.
            cleanup_input,cleanup_prediction=measured_cleanup(bench,trial,owner,model)
            words=settle(bench,owner,cleanup=True);end=rospy.Time.now().to_nsec()
            # A geometric stop may already have happened; then use that first
            # actual input as the brake-origin containment fixture instead.
            candidates=[]
            if injection is not None:
                candidates=[r for r in monitor_rows(trial)if int(r.get('map_version',-1))>=injection['version']and int(r.get('decision_ns',0))>=injection['stamp_ns']]
            first=[];checks=[];eligible=False;false_trigger=False
            if candidates:
                at=min(int(r['decision_ns'])for r in candidates);first=[r for r in candidates if int(r['decision_ns'])==at]
                for r in first:
                    inp=r.get('input');check=dict(source=r['audit_source'],decision_ns=int(r['decision_ns']),safe=is_true(r.get('safe')))
                    try:
                        if not inp:raise RuntimeError('Earliest monitor query has no exact inputs')
                        state=[int(inp['state_ns']),*map(float,inp['q']),*map(float,inp['dq'])]
                        p=model.predict(state,int(r['decision_ns']),np.asarray(inp['commands'],float),inp.get('pending_velocity_upper'))
                        independent=geometry.refined_sweep(p['path']['q'],np.asarray(selected['point'])[None],p['required_m'])
                        lo=float(independent['lower_ratio'][0]);hi=float(independent['upper_ratio'][0])
                        check.update(lower_ratio=lo,upper_ratio=hi,eligible=lo>=1. and hi<=1.05,required_m=p['required_m'].tolist())
                    except RuntimeError as exc:check.update(eligible=False,error=str(exc))
                    checks.append(check)
                eligible=all(c['eligible']for c in checks)
                false_trigger=eligible and any(not is_true(r.get('safe'))for r in first)
                if cleanup_input is None:
                    negative=next((r for r in sorted(candidates,key=lambda r:int(r['decision_ns']))if not is_true(r.get('safe'))and r.get('input')),None)
                    if negative:
                        inp=negative['input'];state=[int(inp['state_ns']),*map(float,inp['q']),*map(float,inp['dq'])]
                        cleanup_prediction=model.predict(state,int(negative['decision_ns']),np.asarray(inp['commands'],float),inp.get('pending_velocity_upper'))
                        cleanup_input=dict(state=state,decision_ns=int(negative['decision_ns']),history=inp['commands'],required_m=cleanup_prediction['required_m'].tolist(),source='first_actual_monitor_stop',pending_velocity_upper=inp.get('pending_velocity_upper'))
            emitters.refresh(actors);emitted=emitters.read();np.savez_compressed(trial/'emitters.npz',rows=emitted)
            after=emitted[(emitted['end']>=words[4])&np.isin(emitted['stage'],[2,3,4,6,7])]
            original=int(np.count_nonzero(after['kind']==1));unknown=int(np.count_nonzero(after['kind']==8))
            if words[24]or original or unknown:raise RuntimeError('S2 boundary actual original/unresolved output after predicate')
            trace=None
            if cleanup_input is not None:
                trace=physical(bench,cleanup_input['decision_ns'],end)
                np.savez_compressed(trial/'cleanup_stop.npz',physics=trace,predicted_ns=cleanup_prediction['path']['times_ns'],predicted_q=cleanup_prediction['path']['q'],required_m=cleanup_prediction['required_m'])
            row=dict(index=index,fixture_V3_index=fixture['index'],requested_speed_mps=fixture['requested_peak_material_speed_mps'],session=str(bench.folder),trial=str(trial),hot_actor_reuse=reused,
                final_build_sha256=fingerprint,controller_fingerprint=bench.identity['actual_fingerprint'],construction=construction,construction_error=error,selected=selected,injection=injection,setup_unpaused_mono_ns=unpaused,
                first_actual_queries=first,independent_first_query_checks=checks,independent_boundary_eligible=eligible,monitor_false_trigger=false_trigger,monitor_queries=candidates,
                cleanup_input=cleanup_input,cleanup_physical_saved=trace is not None,cleanup_physical_sha256=sha(trial/'cleanup_stop.npz')if trace is not None else None,
                original_after_decision=original,unresolved_after_decision=unknown,final_words=words,emitter_slice_sha256=sha(trial/'emitters.npz'),deliberate_bench_stimulus_not_task=True,
                boundary_protocol='first_actual_query_then_immediate_cleanup_v2',false_trigger_scope='Only the tied earliest actual queries at the independently certified boundary origin. Later queries are retained separately; their later origins may legitimately approach the margin.')
            save(folder/'trials'/('%04d.json'%index),row);rows.append(row)
            valid=[r for r in rows if r['independent_boundary_eligible']]
            print('S2 boundary actual attempts',len(rows),'independent in-band',len(valid),'monitor false',sum(r['monitor_false_trigger']for r in valid),flush=True)
    save(folder/'collection.json',dict(attempts=len(rows),final_build_sha256=fingerprint,independent_in_band=sum(r['independent_boundary_eligible']for r in rows),false_triggers=sum(r['monitor_false_trigger']for r in rows),qualified=False,reason='Requires closed-session whole-material1ms containment scoring and at least1000 independently eligible segments.'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--attempts',type=int,default=20);p.add_argument('--hot',action='store_true');a=p.parse_args()
    final=json.loads((OUT/'P3/final_build.json').read_text());sys.path.insert(0,str(Path(final['actors']['limiter']['file']).parent))
    with allocation('S2 actual production independently constructed boundary stimuli'):run(a.attempts,a.hot)

"""Validate real EtP decision journals, including explicit window censoring."""
import math
from round26_common import *

def exploration_required(row,events,lo,hi):
    if row.get('rehearsal')=='R-EtP':return True
    return any(r.get('kind')=='goal_signoff_completed'and type(r.get('ros_ns'))is int and lo<=r['ros_ns']<=hi and r.get('receipt',{}).get('accepted')is False for r in events)

def qualify(folder,lo,hi):
    directory=Path(folder)/'viscdf_audit';progress=directory/'etp_progress.jsonl';done=directory/'etp_decisions.jsonl'
    errors=[];events=[];results=[]
    if not progress.exists():errors.append('EtP progress journal missing')
    else:
        for expected,line in enumerate(progress.read_text().splitlines(),1):
            row=json.loads(line)
            if row.get('event_sequence')!=expected:errors.append('EtP progress sequence gap')
            if type(row.get('ros_ns'))is not int or type(row.get('monotonic_ns'))is not int:errors.append('EtP event time missing')
            events.append(row)
    if done.exists():results=[json.loads(l)for l in done.read_text().splitlines()if l.strip()]
    if any('error'in r for r in results):errors.append('EtP actor exception, not natural window censoring')
    prepared=json.loads((Path(folder)/'prepared.json').read_text());registration=json.loads(Path(prepared['environment']['CARE_ROUND25_REGISTRATION_FILE']).read_text());window=registration['rows'][prepared['index']]
    completed_sequences={r.get('sequence')for r in events if r.get('kind')=='decision_completed'and type(r.get('ros_ns'))is int and lo<=r['ros_ns']<=hi}
    exploration=[r for r in results if r.get('sequence')in completed_sequences and r.get('action')in('exploration_exhausted_hold','no_signed_exploration_hold','execute_signed_exploration')and r.get('complete')is True]
    require_exploration=exploration_required(window,events,lo,hi)
    if require_exploration and not exploration:errors.append('Round29 requires a complete exploration decision in R-EtP or a goal-blocked window')
    for result in [r for r in results if r.get('candidate_batches')is not None]:
        if not(type(result.get('start_wall_ns'))is int and type(result.get('end_wall_ns'))is int and result['end_wall_ns']>=result['start_wall_ns']):
            errors.append('EtP decision start/end timestamps missing')
        if type(result.get('evaluated_candidates'))is not int or result['evaluated_candidates']!=sum(len(b['candidates'])for b in result['candidate_batches']):errors.append('EtP candidate count incomplete')
        if type(result.get('ray_wall_s'))not in(int,float)or result['ray_wall_s']<0 or not math.isfinite(result['ray_wall_s']):errors.append('EtP ray time missing')
        if 'selected_view'not in result or 'selected_gain'not in result:errors.append('EtP selected view/gain fields missing')
    selected=[r for r in events if r.get('kind')=='decision_started'and lo<=r['ros_ns']<=hi]
    if not selected:errors.append('No actual EtP decision started')
    identities=[r['sequence']for r in selected]
    if len(set(identities))!=len(identities):errors.append('Duplicate EtP decision identity')
    all_candidates=[];signed=[];censored=[];durations=[]
    heartbeats=[r for r in events if r.get('kind')=='actor_heartbeat'and lo<=r['ros_ns']<=hi]
    last_heartbeat=None if not heartbeats else heartbeats[-1]
    if last_heartbeat is None or hi-last_heartbeat['ros_ns']>200_000_000:
        errors.append('EtP actor liveness is not proven at the window boundary')
    for first in selected:
        seq=first['sequence'];steps=[r for r in events if r.get('sequence')==seq]
        identity=first.get('map_identity')
        if not isinstance(identity,dict)or not isinstance(identity.get('instance'),str)or not identity.get('instance'):
            errors.append('EtP consumed map identity missing/type-invalid')
        elif any(type(identity.get(k))is not int or identity[k]<0 for k in('epoch','revision','snapshot_stamp_ns','map_update_stamp_ns','consumed_ros_ns')):
            errors.append('EtP map version/time fields missing/type-invalid')
        starts={};completed={};routes={};route_done={};sizes=[];terminal=[]
        for event in steps:
            kind=event['kind']
            if kind=='candidate_batch_started':
                size=event['requested'];sizes.append(size)
                if sizes not in([32],[32,64]):errors.append('EtP32/64 batch contract changed')
                if size==64 and (sum(k[0]==32 for k in completed)!=32 or any(v['G']for k,v in completed.items()if k[0]==32)):
                    errors.append('EtP64 retry occurred before32 zero gains')
            elif kind=='candidate_started':
                key=(event['batch_size'],event['index'])
                if key in starts:errors.append('Duplicate EtP candidate start')
                starts[key]=event
            elif kind=='candidate_completed':
                value=event['candidate'];key=(event['batch_size'],value['index'])
                if key not in starts or key in completed:errors.append('Unbound EtP candidate completion')
                completed[key]=value;all_candidates.append(value)
                try:
                    expected=value['G']*math.exp(-.5*value['distance_rad'])
                    if type(value['G'])is not int or value['G']<0 or not math.isfinite(value['score'])or not math.isclose(value['score'],expected,rel_tol=1e-12,abs_tol=1e-12):
                        errors.append('EtP gain/score type or rule mismatch')
                    if not isinstance(value.get('filter'),dict)or type(value['filter'].get('accepted'))is not bool:errors.append('EtP native filter outcome missing')
                    if len(value['q'])!=7 or not all(type(x)in(int,float)and math.isfinite(x)for x in value['q']):errors.append('EtP candidate pose missing/type-invalid')
                except (KeyError,TypeError,ValueError):errors.append('Incomplete EtP completed candidate')
            elif kind=='exploration_signoff_started':
                rank=event['rank']
                if rank not in(1,2,3,4)or rank in routes:errors.append('EtP route budget or identity changed')
                routes[rank]=event
            elif kind=='exploration_signoff_completed':
                rank=event['rank'];receipt=event['receipt']
                if rank not in routes or rank in route_done:errors.append('Unbound EtP route result')
                route_done[rank]=receipt;signed.append(receipt)
                if type(receipt.get('accepted'))is not bool:errors.append('EtP route disposition missing')
                if receipt.get('accepted')and(not receipt.get('motion_authorized')or not receipt.get('actual_native_outcome')or not receipt.get('signoff_identity')):
                    errors.append('EtP positive route lacks actual native commitment')
            elif kind=='goal_signoff_completed':
                receipt=event['receipt']
                if type(receipt.get('accepted'))is not bool:errors.append('EtP goal disposition missing')
                if receipt.get('accepted')and(not receipt.get('motion_authorized')or not receipt.get('actual_native_outcome')or not receipt.get('signoff_identity')):
                    errors.append('EtP positive goal lacks actual native commitment')
            elif kind in('decision_completed','original_goal_reached','window_end_right_censor')and not event.get('terminal_only'):terminal.append(event)
        pending_candidates=sorted(set(starts)-set(completed));pending_routes=sorted(set(routes)-set(route_done))
        if not terminal:
            # ROS may terminate after the final clock boundary while a native
            # call is outstanding. The persistent progress journal explicitly
            # identifies that unfinished operation; it is not a missing gain.
            if (last_heartbeat is None or last_heartbeat.get('worker_status')!='running'or
                    last_heartbeat.get('worker_thread_alive')is not True):
                errors.append('Unfinished EtP decision lacks a live worker at the recorded boundary')
            if not any(r['kind']in('native_plan_context','goal_signoff_completed')for r in steps):
                errors.append('Censored EtP request has no actual native receiver/planning evidence')
            censored.append(dict(sequence=seq,pending_candidates=pending_candidates,pending_routes=pending_routes,
                last_stage=next((r['kind']for r in reversed(steps)if r['kind']!='actor_heartbeat'),'none'),reason='Recorded window boundary; no invented completion values'))
        elif terminal[-1]['kind']=='window_end_right_censor':
            if terminal[-1]['ros_ns']<hi-200_000_000:errors.append('EtP shutdown preceded the natural window boundary')
            censored.append(dict(sequence=seq,pending_candidates=pending_candidates,pending_routes=pending_routes,last_stage=steps[-1]['kind']))
        elif terminal[-1]['kind']=='decision_completed':
            action=terminal[-1].get('action')
            if action in('exploration_exhausted_hold','no_signed_exploration_hold','execute_signed_exploration')and not sizes:
                errors.append('EtP exploration outcome lacks its candidate batches')
            if action=='exploration_exhausted_hold'and(sizes!=[32,64]or any(v['G']for v in completed.values())):
                errors.append('EtP exhaustion lacks32+64 zero-gain candidates')
            if pending_candidates or pending_routes:errors.append('Completed EtP decision has unfinished candidates/routes')
            for size in sizes:
                if sum(k[0]==size for k in completed)!=size:errors.append('Completed EtP batch is short')
        matching=[r for r in results if r.get('sequence')==seq and not r.get('terminal_only')]
        if len(matching)>1:errors.append('Duplicate EtP terminal result')
        if matching and 'wall_s'in matching[0]:
            value=matching[0]['wall_s']
            if type(value)not in(int,float)or not math.isfinite(value)or value<0:errors.append('EtP decision duration invalid')
            else:durations.append(float(value))
    if(Path(folder)/'diagnostic_abort.json').exists():errors.append('EtP interval was diagnostically aborted')
    receipt=dict(qualified=not errors,errors=errors,decisions_started=len(selected),completed_results=sum(not r.get('terminal_only')for r in results),
        complete_exploration_decisions=len(exploration),exploration_required=require_exploration,
        observer_terminal_records=sum(bool(r.get('terminal_only'))for r in results),
        evaluated_candidates=len(all_candidates),native_route_results=len(signed),right_censored_decisions=censored,
        last_actor_heartbeat=last_heartbeat,
        completed_decision_wall_s=durations,progress_sha256=sha(progress)if progress.exists()else None,
        decision_results_sha256=sha(done)if done.exists()else None,
        censoring_scope='Only unfinished operations at the recorded60s window boundary are censored. Actor exceptions fail qualification. Completed operations retain exact candidate/gain/score/native disposition.')
    save(Path(folder)/'EtP_record_qualification.json',receipt);return receipt

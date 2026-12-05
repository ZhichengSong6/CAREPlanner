"""Physical TB1 fit/validation: no future command or later map leakage."""
import json
from pathlib import Path
import numpy as np
from round23_common import OUT,WORKTREE,save,sha
from command_proof import WIRE
from tb1_motion import Motion
from tb1_materials import LINKS,SPEED_UPPER,bins,differences,speeds,interpolate,description,levers,bin_speed

PHYSICS=np.dtype([('ns','<i8'),('state','<f8',(28,)),('contacts','<u4')])
STOP_EVENT=np.dtype([('seq','<u8'),('mono','<u8'),('sim','<u8'),('stage','<u8'),('kind','<u8'),('latched','<u8'),('owner','<u8'),('latch_mono','<u8'),('v','<f8',7)])

def load_trials(cohort):
    return [json.loads(f.read_text()) for f in sorted((OUT/'TB1'/cohort/'trials').glob('*.json'))]

class Session:
    def __init__(self,path):
        self.path=Path(path);file=self.path/'physics.bin'
        self.trailing_bytes=file.stat().st_size%PHYSICS.itemsize
        self.physics=np.memmap(file,dtype=PHYSICS,mode='r',shape=(file.stat().st_size//PHYSICS.itemsize,))
        if not len(self.physics) or np.any(np.diff(self.physics['ns'])!=1_000_000):raise RuntimeError('Interior physical trace gap')
        save(self.path/'physics_integrity.json',dict(complete_frames=len(self.physics),
            first_complete_ns=int(self.physics['ns'][0]),last_complete_ns=int(self.physics['ns'][-1]),
            trailing_bytes_retained=self.trailing_bytes,interior_gaps=0,
            scope='A shutdown tail outside all completed trial scopes is retained but never decoded as a physical frame. Each trial separately requires complete1ms coverage through its recorded end.'))
        parts=[]
        for file in (self.path/'command_audit').glob('*.bin'):
            if file.stat().st_size%WIRE.itemsize:raise RuntimeError('Partial command producer row')
            values=np.fromfile(str(file),WIRE)
            if len(values) and (values['seq'][0]!=1 or np.any(np.diff(values['seq'].astype(np.int64))!=1)):
                raise RuntimeError('Command producer sequence gap')
            if np.any(values['end']<values['begin']):raise RuntimeError('Invalid command interval')
            parts.append(values)
        rows=np.concatenate(parts);self.commands=rows[rows['stage']==3];self.commands=self.commands[np.argsort(self.commands['end'],kind='stable')]

    def observed(self,start,end):
        if self.physics['ns'][-1]<end:raise RuntimeError('Physical trace ends before completed trial scope')
        i=np.searchsorted(self.physics['ns'],start-1_000_000);j=np.searchsorted(self.physics['ns'],end,side='right')
        rows=self.physics[i:j]
        if not len(rows) or rows['ns'][0]>start or rows['ns'][-1]<end-2_000_000 or np.any(np.diff(rows['ns'])!=1_000_000):
            raise RuntimeError('Incomplete1ms physical scope')
        times=np.column_stack((rows['ns']-1_000_000,rows['ns'])).reshape(-1)
        q=np.stack((rows['state'][:,:7],rows['state'][:,14:21]),axis=1).reshape(-1,7)
        dq=np.stack((rows['state'][:,7:14],rows['state'][:,21:28]),axis=1).reshape(-1,7)
        keep=(times>=start)&(times<=end)
        return times[keep],q[keep],dq[keep],int(rows['contacts'].sum())

    def known_history(self,row,state_ns=None):
        # Only limiter publications completed before the actual predicate.
        # Actual future brake outputs can be used for evaluation, never input.
        if state_ns is None:state_ns=int(row['state_at_decision'][0])
        decision=row['decision_ns'];mono=row['decision_words'][4]
        known=self.commands[(self.commands['pid']==row['limiter_pid'])&(self.commands['end']<=mono)]
        if not len(known):raise RuntimeError('No causal issued-command history')
        order=np.argsort(known['sim'],kind='stable');known=known[order]
        keep=np.r_[known['sim'][1:]!=known['sim'][:-1],True];known=known[keep]
        first=max(0,int(np.searchsorted(known['sim'],state_ns,side='right'))-1);known=known[first:]
        if not len(known) or known['sim'][0]>state_ns:raise RuntimeError('State not covered by issued history')
        return known['sim'].astype(np.int64),known['v'].copy()

def latency(row):
    path=Path(row['latch']+'.events.bin');events=np.fromfile(str(path),STOP_EVENT)
    decision=row['decision_words'][4];latch=row['decision_words'][5]
    actual=events[(events['stage']==7)&(events['kind']==2)&(events['mono']>=decision)]
    if not len(actual):raise RuntimeError('No actual stock writeSim brake output')
    limiter=events[(events['stage']==3)&(events['kind']==2)&(events['latched']==1)&(events['mono']>=decision)]
    if not len(limiter):raise RuntimeError('No production limiter brake publication')
    # The same stop-file lock covers limiter sidecar write, ROS publication,
    # and its event. Therefore the first following hardware write cannot
    # precede that trusted limiter brake command. An earlier owned delay-
    # profile output is separately reported, not mislabeled as deceleration.
    derived=actual[actual['mono']>=limiter[0]['mono']]
    if not len(derived):raise RuntimeError('No limiter-derived writeSim brake command')
    first=derived[0]
    return dict(decision_to_profile_us=(int(actual[0]['mono'])-decision)/1000.,
        decision_to_decelerated_us=(int(first['mono'])-decision)/1000.,
        decision_to_decelerated_sim_ns=max(0,int(first['sim'])-row['decision_ns']),
        first_limiter_brake_mono_ns=int(limiter[0]['mono']),first_limiter_derived_writeSim_ns=int(first['sim']),
        decision_to_latch_us=(latch-decision)/1000.,
        latch_to_stage_us={str(stage):None if not row['final_words'][8+stage] else (row['final_words'][8+stage]-latch)/1000. for stage in (2,3,4,7)})

def planned_origin(row):
    knots=row['reference_knots'];time=(row['decision_ns']-row['begin_ros_ns'])/1e9
    i=int(np.searchsorted([k['t_s'] for k in knots],time,side='right'))-1;i=max(0,min(i,len(knots)-1))
    if i==len(knots)-1:return np.asarray(knots[i]['q']),np.zeros(7)
    a,b=knots[i:i+2];dt=b['t_s']-a['t_s'];s=np.clip((time-a['t_s'])/dt,0.,1.)
    q0,q1=np.asarray(a['q']),np.asarray(b['q']);v0,v1=np.asarray(a['v']),np.asarray(b['v'])
    delta=q1-q0
    curve=dt*(v0-v1)/8 if np.all(abs(delta-.5*dt*(v0+v1))<=1e-9) else np.zeros(7)
    return q0+s*delta+4*s*(1-s)*curve,(delta+4*(1-2*s)*curve)/dt

def feature(row,session,motion,oracle,parts,lever,latency_ns,validate_recorded_state_ages=False):
    state=np.asarray(row['state_at_decision'],float);times,commands=session.known_history(row)
    prediction=motion.predict(state[1:8],state[8:15],int(state[0]),row['decision_ns'],times,commands,latency_ns=latency_ns)
    t,q,dq,contacts=session.observed(row['start_ns'],row['end_ns'])
    if contacts:raise RuntimeError('Physical calibration contact cannot qualify')
    scope=t>=row['decision_ns'];tb=t[scope];qb=q[scope]
    qp=interpolate(prediction['times_ns'],prediction['q'],tb)
    origin_speed=bin_speed(lever,prediction['command'][:1])[0]
    brake_error=differences(oracle,parts,qp,qb);brake_bins=bins(origin_speed)
    normal_scope=t<row['decision_ns'];normal_t=t[normal_scope];normal_actual=q[normal_scope]
    with np.load(row['raw']) as raw:
        if 'reference' not in raw or not len(raw['reference']):raise RuntimeError('No normal reference-state recording')
        reference=raw['reference'].copy()
        measured=raw['joint'].copy() if validate_recorded_state_ages else None
    evaluated_ages=[row['decision_ns']-int(state[0])]
    if validate_recorded_state_ages:
        aged=measured[(measured[:,0]>=row['decision_ns']-50_000_000)&(measured[:,0]<=row['decision_ns'])]
        for older in aged:
            if int(older[0])==int(state[0]):continue
            age_t,age_commands=session.known_history(row,state_ns=int(older[0]))
            old_prediction=motion.predict(older[1:8],older[8:15],int(older[0]),row['decision_ns'],age_t,age_commands,latency_ns=latency_ns)
            old_q=interpolate(old_prediction['times_ns'],old_prediction['q'],tb)
            brake_error=np.maximum(brake_error,differences(oracle,parts,old_q,qb))
            evaluated_ages.append(row['decision_ns']-int(older[0]))
    normal_keep=(normal_t>=reference[0,0])&(normal_t<=reference[-1,0]);normal_t=normal_t[normal_keep];normal_actual=normal_actual[normal_keep]
    normal_q=interpolate(reference[:,0],reference[:,1:8],normal_t)
    normal_v=interpolate(reference[:,0],reference[:,8:15],normal_t)
    normal_error=differences(oracle,parts,normal_q,normal_actual);normal_bins=bins(bin_speed(lever,normal_v))
    planned_q,planned_v=planned_origin(row)
    planned_prediction=motion.predict(planned_q,planned_v,row['decision_ns'],row['decision_ns'],
        [row['decision_ns']],[planned_v],latency_ns=latency_ns)
    planned_stop_q=interpolate(planned_prediction['times_ns'],planned_prediction['q'],tb)
    planned_stop_error=differences(oracle,parts,planned_stop_q,qb)
    planned_stop_bins=np.repeat(bins(bin_speed(lever,planned_v[None])) ,len(tb),axis=0)
    normal_error=np.concatenate((normal_error,planned_stop_error));normal_bins=np.concatenate((normal_bins,planned_stop_bins))
    physical_i=int(np.argmin(abs(t-row['decision_ns'])));actual_origin_speed=speeds(oracle,parts,q[physical_i:physical_i+1],dq[physical_i:physical_i+1],upper=False)[0]
    actual_origin_speed_upper=speeds(oracle,parts,q[physical_i:physical_i+1],dq[physical_i:physical_i+1])[0]
    # Classify the incoming motion, not its response to the stop. The prior
    # symmetric window could include the first actual brake output.
    near=np.array([int(np.argmin(abs(t-(row['decision_ns']+shift)))) for shift in (-11_000_000,-1_000_000)])
    near_speed=speeds(oracle,parts,q[near],dq[near],upper=False).max(axis=1)
    acceleration=(near_speed[1]-near_speed[0])/max(1e-9,(int(t[near[1]])-int(t[near[0]]))/1e9)
    displacement=differences(oracle,parts,np.repeat(prediction['q'][:1],len(prediction['q']),axis=0),prediction['q']).max(axis=0)
    measured_displacement=differences(oracle,parts,np.repeat(q[physical_i:physical_i+1],len(qb),axis=0),qb).max(axis=0)
    return dict(normal_error=normal_error,normal_bins=normal_bins,brake_error=brake_error,brake_bins=brake_bins,
        origin_speed=origin_speed,actual_origin_speed=actual_origin_speed,actual_origin_speed_upper=actual_origin_speed_upper,predicted_displacement=displacement,measured_displacement=measured_displacement,
        normal_samples=len(normal_t),planned_stop_samples=len(tb),brake_samples=len(tb),physical_acceleration_mps2=acceleration,
        state_age_ns=row['decision_ns']-int(state[0]),actual_multi_joints=int(np.count_nonzero(abs(dq[physical_i])>=.01)),
        source_history_samples=len(times),future_command_rows_used=0,evaluated_state_ages_ns=evaluated_ages)

def stats(v):
    return dict(n=len(v),p50=float(np.percentile(v,50)),p99=float(np.percentile(v,99)),maximum=float(max(v)))

def run(cohort,mode):
    from a1_oracle import Oracle
    from stock_compare_score import materials
    rows=load_trials(cohort)
    if not rows:raise RuntimeError('No fresh physical trials')
    if mode=='fit' and cohort!='fit':raise RuntimeError('Validation results cannot fit the model')
    sessions={path:Session(path) for path in sorted({r['session'] for r in rows})};motion=Motion();oracle=Oracle();parts,geometry_sha=materials();lever=levers(oracle,parts)
    latencies=[latency(r) for r in rows]
    if mode=='fit':
        # Joint trajectories advance in simulation time. Wall delay is
        # reported independently and must not be substituted as sim motion.
        measured=max(r['decision_to_decelerated_sim_ns'] for r in latencies)
        latency_ns=int(measured)+10_000_000
        raw_max={name:np.full((7,len(SPEED_UPPER)),np.nan) for name in ('normal','brake')}
        counts={name:np.zeros((7,len(SPEED_UPPER)),int) for name in ('normal','brake')}
    else:
        parameters=json.loads((OUT/'TB1/parameters.json').read_text());latency_ns=parameters['latency_ns']
        envelope=np.asarray([[np.nan if v is None else v for v in parameters['e_m'][link]] for link in LINKS])
    summaries=[];violations=[]
    for number,row in enumerate(rows):
        f=feature(row,sessions[row['session']],motion,oracle,parts,lever,latency_ns,validate_recorded_state_ages=mode!='fit')
        details={}
        for phase in ('normal','brake'):
            errors=f[phase+'_error'];indices=f[phase+'_bins']
            if phase=='brake':indices=np.repeat(indices[None],len(errors),axis=0)
            if mode=='fit':
                for link in range(7):
                    for b in np.unique(indices[:,link]):
                        selected=indices[:,link]==b;value=float(errors[selected,link].max())
                        old=raw_max[phase][link,b];raw_max[phase][link,b]=value if np.isnan(old) else max(old,value);counts[phase][link,b]+=int(selected.sum())
            else:
                limits=np.column_stack([envelope[link,indices[:,link]] for link in range(7)])
                failed=~np.isfinite(limits)|(errors>limits)
                details[phase]=dict(material_pose_checks=int(errors.size),failed_checks=int(failed.sum()),max_error_m=float(errors.max()),
                    worst_ratio=float(np.nanmax(np.divide(errors,limits,out=np.full_like(errors,np.nan),where=limits>0))))
                if np.any(failed):violations.append(dict(index=row['index'],phase=phase,failed_checks=int(failed.sum())))
        summary=dict(index=row['index'],cohort=cohort,latency=latencies[number],state_age_ns=f['state_age_ns'],
            actual_origin_material_speed_mps=f['actual_origin_speed'].tolist(),actual_origin_material_speed_upper_mps=f['actual_origin_speed_upper'].tolist(),predicted_origin_material_speed_mps=f['origin_speed'].tolist(),
            predicted_displacement_m=f['predicted_displacement'].tolist(),measured_displacement_m=f['measured_displacement'].tolist(),
            normal_samples=f['normal_samples'],planned_stop_samples=f['planned_stop_samples'],brake_samples=f['brake_samples'],physical_acceleration_mps2=f['physical_acceleration_mps2'],
            actual_multi_joints=f['actual_multi_joints'],source_history_samples=f['source_history_samples'],future_command_rows_used=0,
            evaluated_state_ages_ns=f['evaluated_state_ages_ns'],
            controller_fingerprint=row['controller_fingerprint'],checks=details)
        summaries.append(summary);save(OUT/'TB1'/cohort/'features'/('%04d.json'%row['index']),summary)
        if (number+1)%20==0:print('TB1',mode,number+1,'/',len(rows),'violating phases',len(violations),flush=True)
    distributions=dict(L_profile_us=stats([r['decision_to_profile_us'] for r in latencies]),
        L_decelerated_us=stats([r['decision_to_decelerated_us'] for r in latencies]),
        state_age_ms=stats([r['state_age_ns']/1e6 for r in summaries]))
    if mode=='fit':
        e={};raw={};observations={}
        for index,link in enumerate(LINKS):
            normal=raw_max['normal'][index];brake=raw_max['brake'][index]
            merged=np.fmax(normal,brake);values=[]
            for b,value in enumerate(merged):
                # Preserve unsupported bins. Cumulative lower-speed maxima
                # can increase a high bin, never inflate a low bin from above.
                values.append(None if np.isnan(value) else float(1.2*np.nanmax(merged[:b+1])+1e-9))
            e[link]=values
            raw[link]={phase:[None if np.isnan(x) else float(x) for x in raw_max[phase][index]] for phase in ('normal','brake')}
            observations[link]={phase:counts[phase][index].tolist() for phase in ('normal','brake')}
        parameters=dict(schema='care_tb1_v1_candidate',qualified=False,latency_ns=latency_ns,maximum_state_age_ns=50_000_000,
            limiter_period_ns=10_000_000,acceleration_rad_s2=[3,3,4,4,6,6,6],hard_floor_m=.005,speed_upper_mps=SPEED_UPPER.tolist(),
            e_m=e,lever_m={link:lever[i].tolist() for i,link in enumerate(LINKS)},raw_error_max_m=raw,observations=observations,distributions=distributions,fit_trials=len(rows),
            implementation_sha256=sha(WORKTREE/'src/care_confidence_map/include/care_confidence_map/tb1_motion.hpp'),geometry_sha256=geometry_sha,
            actuation_sha256=sha(OUT/'TB1/actuation_candidate_build.json'),method=description(),validation_used_for_fit=False,
            L_definition='Maximum actual simulation-time decision->first decelerated writeSim command in fit, plus one10ms limiter period. Wall delay and first owned delay-profile output are reported separately; clocks are never substituted.')
        save(OUT/'TB1/parameters.json',parameters)
        save(OUT/'TB1/freeze.json',dict(parameter_sha256=sha(OUT/'TB1/parameters.json'),actuation_sha256=parameters['actuation_sha256'],fit_cohort=cohort))
    else:
        actual=np.asarray([s['actual_origin_material_speed_mps'] for s in summaries]).max(axis=1)
        actual_upper=np.asarray([s['actual_origin_material_speed_upper_mps'] for s in summaries]).max(axis=1)
        strata=dict(highest20=int(np.count_nonzero(actual>=.8*2.05*1.1)),near_zero=int(np.count_nonzero(actual_upper<=.02)),
            accelerating=int(sum(s['physical_acceleration_mps2']>.05 for s in summaries)),decelerating=int(sum(s['physical_acceleration_mps2']<-.05 for s in summaries)),
            multi_joint=int(sum(s['actual_multi_joints']>=2 for s in summaries)))
        required=dict(highest20=60,near_zero=50,accelerating=50,decelerating=50,multi_joint=100)
        assessment=dict(qualified=False,physical_tube_pass=not violations,trial_count=len(rows),violations=violations,
            strata=strata,strata_pass=all(strata[k]>=v for k,v in required.items()),required=required,actual_max_origin_speed_mps=float(actual.max()),
            domain_reached=bool(actual.max()>=2.05*1.1),distributions=distributions,
            retrospective_125_69_104_complete=False,parameter_sha256=sha(OUT/'TB1/parameters.json'),method=description(),
            scope='New physical trials only. Final qualification also requires the three stock historical trials and complete source/controller/build checks.')
        freeze=json.loads((OUT/'TB1/freeze.json').read_text())
        expected_controller='eb5c9ab81f15e46b4464e00e53ab278527ca4ac928937d2fb01bf8ba11df6edd'
        tracker='aaa340bd26f64dfd612ec6a732bb88d337e74a526208aa6741b35be016b0750f'
        assessment.update(
            latency_model_covers=all(r['decision_to_decelerated_sim_ns']<=latency_ns for r in latencies),
            latency_reserve_one_period_kept=max(r['decision_to_decelerated_sim_ns'] for r in latencies)+10_000_000<=latency_ns,
            maximum_decelerated_latency_sim_ns=max(r['decision_to_decelerated_sim_ns'] for r in latencies),
            state_age_supported=all(0<=r['state_age_ns']<=parameters['maximum_state_age_ns'] for r in summaries),
            controller_consistent=all(r['controller_fingerprint']==expected_controller for r in rows),
            actuation_build_consistent=all(r['actuation_build_sha256']==freeze['actuation_sha256'] for r in rows),
            tracker_consistent=all(r['tracker_sha256']==tracker for r in rows),
            original_after_latch=sum(r['original_after_latch'] for r in rows),
            parameter_still_frozen=sha(OUT/'TB1/parameters.json')==freeze['parameter_sha256'],
            independent_seed=json.loads((OUT/'TB1'/cohort/'pre_exposure.json').read_text())['independent_seed'])
        ages=[age for r in summaries for age in r['evaluated_state_ages_ns']]
        assessment['all_recorded_state_age_ms']=stats(np.asarray(ages)/1e6)
        assessment['state_age_coverage_ms']=sorted(set(int(age//1_000_000) for age in ages))
        save(OUT/'TB1'/cohort/'assessment.json',assessment)
    print('TB1',mode,'completed',len(rows),flush=True)

if __name__=='__main__':
    import sys
    from exclusive_compute import allocation
    with allocation('offline TB1 material error evaluation'):run(sys.argv[1],sys.argv[2])

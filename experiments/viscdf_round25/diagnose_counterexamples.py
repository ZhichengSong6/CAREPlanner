"""Joint-wise reconstruction of the two fixed old counterexamples."""
import sys
import numpy as np
from round25_common import *
from development_data import Archives,ReadOnlySession,interpolate,Motion
sys.path.extend([str(ROOT/'.worktrees/online-planner-612/scripts'),str(ROOT/'.worktrees/online-planner-612/experiments/online_handoff_612')])

def point(oracle,q,link,local):
    t=oracle.transforms(np.asarray(q)[None])[link][0];return t[:3,:3]@local+t[:3,3]

def run():
    from a1_oracle import Oracle
    oracle=Oracle();model=json.loads((R24/'TB2/e_M.json').read_text());motion=Motion();archives=Archives();session=None;rows=[]
    cases=[('V4_452',R24/'TB2/V4/trials/0452.json'),('boundary_197',R24/'TB2/pre_M_correction/P3/S2/boundary/trials/0197.json')]
    try:
        for name,file in cases:
            row=json.loads(file.read_text())
            if name=='V4_452':
                proof=json.loads((R24/'diagnostics/V4_independent_counterexamples.json').read_text())['trials'][0]
                witness=max(proof['actual_point_counterexamples'],key=lambda r:r['excess_mm']);state=np.asarray(row['state_at_decision']);decision=row['decision_ns']
                session=ReadOnlySession(row['session'],archives);ht,hv=session.known_history(row)
                t,q,dq,contacts=session.observed(decision-15_000_000,row['end_ns']);history=np.c_[ht,hv]
                latency=json.loads((R24/'TB2/V4/features/0452.json').read_text())['latency']
                flags=dict(position_limit_envelope=row['position_limit_envelope'],producer_original_after_latch=row['original_after_latch'])
                ramp=session.commands[(session.commands['pid']==row['limiter_pid'])&(session.commands['kind']==2)&(session.commands['sim']>=decision)&(session.commands['sim']<=row['end_ns'])].copy()
            else:
                proof=json.loads((R24/'diagnostics/boundary197_independent.json').read_text());witness=max(proof['sampled_point_counterexamples'],key=lambda r:r['excess_mm']);inp=row['cleanup_input'];state=np.asarray(inp['state']);decision=inp['decision_ns'];history=np.asarray(inp['history']);ht=history[:,0].astype(np.int64);hv=history[:,1:]
                packet=Path(row['trial'])/'cleanup_stop.npz'
                with np.load(packet)as z:p=z['physics'].copy()
                t=np.column_stack((p['ns']-1_000_000,p['ns'])).reshape(-1);q=np.stack((p['state'][:,:7],p['state'][:,14:21]),axis=1).reshape(-1,7);dq=np.stack((p['state'][:,7:14],p['state'][:,21:28]),axis=1).reshape(-1,7);contacts=int(p['contacts'].sum())
                with np.load(Path(row['trial'])/'emitters.npz')as z:emitters=z['rows'].copy()
                brake=emitters[(emitters['stage']==7)&(emitters['kind']==2)&(emitters['sim']>=decision)];limiter=emitters[(emitters['stage']==3)&(emitters['kind']==2)&(emitters['sim']>=decision)]
                derived=brake[brake['begin']>=limiter['begin'].min()]if len(limiter)else brake[:0]
                latency=dict(decision_to_first_brake_sim_ns=None if not len(brake)else int(brake['sim'].min())-decision,
                             decision_to_limiter_derived_brake_sim_ns=None if not len(derived)else int(derived['sim'].min())-decision)
                flags=dict(producer_original_after_decision=row['original_after_decision'],unresolved_after_decision=row['unresolved_after_decision'],boundary_input_source=inp.get('source'))
                ramp=limiter.copy()
            prediction=motion.predict(state[1:8],state[8:15],int(state[0]),decision,ht,hv,latency_ns=21_000_000)
            wtime=witness['sim_ns'];pred=np.asarray(witness['q_predicted']);actual=np.asarray(witness['q_actual']);computed=interpolate(prediction['times_ns'],prediction['q'],[wtime])[0]
            if not np.allclose(computed,pred,rtol=0,atol=1e-12):raise RuntimeError('Canonical witness forecast differs')
            link=witness['link'];local=np.asarray(witness['local_material_point_m']);lever=np.asarray(model['lever_m'][link]);delta=actual-pred
            jointrows=[];current=pred.copy();previous=point(oracle,current,link,local);summed=np.zeros(3)
            for j in range(7):
                current[j]=actual[j];nextpoint=point(oracle,current,link,local);contribution=nextpoint-previous;summed+=contribution;previous=nextpoint
                jointrows.append(dict(joint=JOINTS[j],position_error_rad=float(delta[j]),global_lever_m=float(lever[j]),error_times_lever_mm=float(abs(delta[j])*lever[j]*1000),ordered_exact_displacement_mm=(contribution*1000).tolist(),ordered_exact_norm_mm=float(np.linalg.norm(contribution)*1000),upstream=bool(lever[j]>0)))
            physical_error=float(np.linalg.norm(point(oracle,actual,link,local)-point(oracle,pred,link,local))*1000)
            if abs(physical_error-float(witness.get('actual_point_error_mm',witness.get('actual_material_point_error_mm'))))>1e-9:raise RuntimeError('Material witness displacement differs')
            before=int(np.searchsorted(t,decision-1_000_000,side='right'))-1;at=int(np.searchsorted(t,decision,side='right'))-1
            acceleration=(dq[at]-dq[before])/max(1e-9,(int(t[at])-int(t[before]))/1e9)
            limits=oracle.limits;slack=np.minimum(q-limits[:,0],limits[:,1]-q);active=np.max(abs(dq[at]))
            phase='delay'if wtime<prediction['brake_start_ns']else'deceleration_ramp'if wtime<prediction['zero_command_ns']else'static_hold'
            command=prediction['command'][0];tau=-float(delta@command)/max(1e-30,float(command@command));residual=delta+tau*command
            ramp=ramp[np.argsort(ramp['sim'],kind='stable')]
            if len(ramp):ramp=ramp[np.r_[ramp['sim'][1:]!=ramp['sim'][:-1],True]]
            step=np.abs(np.diff(ramp['v'],axis=0))if len(ramp)>1 else np.empty((0,7));dt=np.diff(ramp['sim']).astype(float)/1e6
            ramp_evidence=dict(recorded_outputs=len(ramp),period_ms_min_p50_p99_max=None if not len(dt)else np.percentile(dt,[0,50,99,100]).tolist(),
                 maximum_absolute_velocity_rad_s=None if not len(ramp)else np.max(abs(ramp['v']),axis=0).tolist(),
                 maximum_delta_velocity_rad_s=None if not len(step)else step.max(axis=0).tolist(),
                 maximum_step_to_configured10ms_cap_ratio=None if not len(step)else(step/np.asarray([.03,.03,.04,.04,.06,.06,.06])).max(axis=0).tolist(),
                 scope='Recorded published brake outputs; timestep jitter and command-step caps are reported separately. Actual effort is unrecorded.')
            rows.append(dict(name=name,source_trial_sha256=sha(file),material_witness=witness,state_age_ms=(decision-int(state[0]))/1e6,witness_phase=phase,
                 prediction_brake_start_after_ms=(prediction['brake_start_ns']-decision)/1e6,prediction_zero_after_ms=(prediction['zero_command_ns']-decision)/1e6,
                 actual_point_error_mm=physical_error,joint_contributions=jointrows,contribution_sum_mm=(summed*1000).tolist(),
                 actual_velocity_at_decision_rad_s=dq[at].tolist(),actual_acceleration_before_decision_rad_s2=acceleration.tolist(),command_at_predicted_decision_rad_s=command.tolist(),measured_message_velocity_rad_s=state[8:15].tolist(),
                 effective_time_shift_projection_ms=1000*tau,time_shift_projection_explained_fraction=1-float(residual@residual)/max(1e-30,float(delta@delta)),
                 time_shift_scope='Descriptive projection of position error onto issued velocity, not a measured latency or an identified cause.',
                 nearest_actual_joint_limit_rad=slack.min(axis=0).tolist(),actual_joint_limit_violation=bool(np.any(slack<0)),contacts=contacts,
                 latency=latency,producer_checks=flags,limiter_ramp_evidence=ramp_evidence,
                 torque_saturation='Actual joint effort/torque is absent from retained1ms physics and15-column measured-state records; cannot confirm or rule out saturation from these records.',
                 command_loss_scope='Producer integrity and original-after-latch checks retained. Repeated hardware writes at1kHz versus limiter100Hz are expected; no unsupported claim of zero ROS transport loss.',
                 contribution_scope='R*abs(delta_q) is a conservative contribution bound. Ordered exact FK replacements sum vectorially; their norms are order-dependent and must not be added as actual total error.'))
            if session is not None:session.close();session=None;archives.clear()
        save(OUT/'TB3/counterexample_diagnostics.json',dict(rows=rows,predictor_sha256=sha(WORKTREE/'src/care_confidence_map/include/care_confidence_map/tb1_motion.hpp'),prediction_changed=False,latency_changed=False))
        for r in rows:print(r['name'],r['witness_phase'],'error_mm',r['actual_point_error_mm'],'descriptive_time_shift_ms',r['effective_time_shift_projection_ms'],flush=True)
    finally:
        if session is not None:session.close()
        archives.clear()

if __name__=='__main__':
    with allocation('Round25 two fixed counterexample joint decompositions'):run()

"""Retained identity-bound D3/D4 facts; no safety or planner changes."""
import io,zipfile,collections
import numpy as np
from common31 import *
from core_evidence30 import Core,source_lines
from command_proof import WIRE
FROZEN=ROOT/'.runtime_tmp/viscdf_round25/AVX_final/tree'
def opened(tag,round_number=29):
    c=Core.__new__(Core);c.tag=tag
    parent=OUT if round_number==31 else R29 if round_number==29 else STUDY/('viscdf_round'+str(round_number))
    c.path=parent/'paper_windows'/('round'+str(round_number))/(tag+'.zip');c.z=zipfile.ZipFile(c.path);return c
def run():
    c=opened('c639g19026e1');r=c.json('window/result.json');lo=r['clock']['arm_clock_ns'];hi=lo+60000000000
    with np.load(io.BytesIO(c.read('window/physical_distances.npz')))as z:
        t=z['t_ns'].copy();distance=z['distance_signed_m'].copy();cells=z['cell'].copy();links=z['link'].copy();poses=z['q'].copy()
    live=np.flatnonzero((t>=lo)&(t<=hi));bad=live[distance[live]<.01];assert len(bad);first=int(bad[0]);stamp=int(t[first])
    producers=np.concatenate([np.frombuffer(c.read(n),WIRE)for n in c.z.namelist()if n.startswith('window/command_audit/commands_')])
    tracker=producers[(producers['stage']==2)&(producers['sim']>=lo)&(producers['sim']<=stamp)];tracker=tracker[np.argsort(tracker['begin'],kind='stable')]
    owner=int(tracker[-1]['owner']);terminal=c.messages('native/candidate_admission_status.csv',lo,stamp)
    match=[dict(time_ns=ts,fields=f)for ts,f,_ in terminal if f.get('admission_stage')=='terminal'and f.get('committed')=='1'and f.get('execution_stamp_ns')==str(owner)];assert len(match)==1
    original=tracker[(tracker['kind']==1)&(tracker['owner']==owner)];assert len(original);last_nominal=int(original[-1]['sim'])
    braking=tracker[(tracker['kind']==2)&(tracker['owner']==owner)&(tracker['sim']>last_nominal)];assert len(braking)
    native_tracker=c.messages('native/tracker_summary.csv',lo,stamp)
    stops=[dict(time_ns=ts,fields=f)for ts,f,_ in native_tracker if f.get('execution_stamp_ns')==str(owner)and f.get('source')=='primitive_tracking_envelope_hold'];assert len(stops)==1
    identities={f['audit_trajectory_stamp_ns']:f for _,f,_ in c.messages('native/execution_audit_identity.csv',lo,stamp)}
    audits=[dict(published_ns=ts,fields=f)for ts,f,_ in c.messages('native/execution_vbc_summary.csv',lo,stamp)if identities.get(f.get('trajectory_stamp_ns'),{}).get('execution_stamp_ns')==str(owner)]
    assert audits;last=audits[-1]
    launch=c.json('window/launch_classification.json');arm_producer=launch['arm_sim_ns']
    cause=dict(tag=c.tag,core_sha256=sha(c.path),scored_arm_ns=lo,producer_arm_ns=arm_producer,arm_offset_ms=(arm_producer-lo)/1e6,
       initial_distance_mm=float(distance[live[0]]*1000),first_below_execution_margin_ns=stamp,first_below_execution_margin_sim_s=(stamp-lo)/1e9,
       first_below_producer_arm_s=(stamp-arm_producer)/1e9,first_distance_mm=float(distance[first]*1000),minimum_distance_mm=float(distance[live].min()*1000),
       moving_link_index=int(links[first]),UNKNOWN_cell_identity=int(cells[first]),measured_q_at_first=poses[first].tolist(),
       exact_execution_owner=owner,commit_identity=match[0],last_nominal_emitted_ns=last_nominal,first_brake_emitted_ns=int(braking[0]['sim']),
       native_stop=stops[0],last_identity_bound_execution_VBC=last,
       last_VBC_trajectory_epoch_before_crossing_ms=(stamp-int(last['fields']['trajectory_stamp_ns']))/1e6,
       conclusion='The third committed execution owns the crossing. Native primitive tracking-envelope hold precedes the crossing; tracker already emits brake commands. This establishes the motion/stop chronology, not a new braking bound.',
       remaining_uncertainty='Old core lacks every execution-consumed full-map payload, so state-age, tracking and intervening map-update contributions cannot be uniquely separated. No claim that this was a measured5mm violation; no brake model is enabled.')
    assert cause['minimum_distance_mm']>=5
    save(OUT/'P3/D3_motion_origin.json',cause);c.close()
    historical=json.loads((OUT/'PKG/recomputed_legacy36/P1/D3/summary.json').read_text())
    native26=json.loads((OUT/'PKG/recomputed_legacy36/P1/D4/summary.json').read_text())
    rows=[]
    for tag in ['c641dg06023e1','c641dg19026e1','c641dg26028e1','c641dg39026e1','c641dgold015n1']:
        c=opened(tag,31);v=c.json('window/result.json');begin=v['clock']['arm_clock_ns'];end=begin+60000000000
        events=c.messages('native/local_planner_summary.csv',begin,end);terminal=c.messages('native/candidate_admission_status.csv',begin,end)
        unique={}
        for ts,f,_ in terminal:
            if f.get('admission_stage')=='terminal':unique[(f.get('session'),f.get('sequence'),f.get('raw_candidate_stamp_ns'))]=f
        rejected=[f for f in unique.values()if f.get('result')!='safe'and f.get('committed')!='1']
        rows.append(dict(tag=tag,reached=v['reached'],arrival_sim_s=v['arrival_sim_s'],d_min_mm=v['d_min_m']*1000,observation_count=v['observation_count'],
          selection_queries=v.get('selection_VisCDF_queries'),guidance_queries=v.get('guidance_VisCDF_queries'),
          rejection_gates=dict(collections.Counter(f.get('safety_gate',f.get('result'))for f in rejected)),
          hold_events=dict(collections.Counter(f.get('event')for _,f,_ in events if 'hold'in f.get('event',''))),
          core_sha256=sha(c.path),diagnostic_only=True));c.close()
    planner=FROZEN/'src/egocentric_arm_planner/src/local_sparse_scp_planner.cpp'
    tracker_source=FROZEN/'src/egocentric_arm_planner/src/trajectory_execution_manager.cpp'
    feedback=FROZEN/'src/egocentric_arm_planner/scripts/gcdf_rejection_feedback.py'
    save(OUT/'P3/D3_D4_summary.json',dict(historical_D3=historical,historical_D4=native26,new_diagnostics=rows,motion_origin_sha256=sha(OUT/'P3/D3_motion_origin.json'),
       evidence=[source_lines(planner,6081,6121),source_lines(planner,3560,3612),source_lines(tracker_source,748,806),source_lines(feedback,1,52)],
       interpretation='New015N reaches, so it does not reproduce the historical exhausted-replacement hold. The historical event and source still prove that conditional liveness failure. New26 selects once whereas the historical26 selected zero times; neither record overwrites the other.',
       escape_permission='User approved only an independently certified monotone escape segment and its exact initial UNKNOWN cells; no general10mm execution or5mm measured margin relaxation.',
       P0_stop_retained=False,production_modified=False))
    print('D3_D4_IDENTITY_BOUND_CAUSE_COMPLETE',flush=True)
if __name__=='__main__':run()

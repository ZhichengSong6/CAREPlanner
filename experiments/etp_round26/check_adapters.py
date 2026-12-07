"""EtP adapter interval/ownership fixtures; no ROS master or trial starts."""
import argparse,sys,threading,types
import numpy as np
from round26_common import *


def run(version):
    build=json.loads((OUT/'ETP/builds'/(version+'.json')).read_text())
    manifest=json.loads(Path(build['manifest']).read_text());tree=Path(manifest['source_tree'])
    fallback=ROOT/'.runtime_tmp/c636ra002e2retry1/baseline/fixed/runtime'
    # Complete dependency fallback: original99e0a9b plus already audited
    # per-window observer/launcher plumbing. Never execute those launchers.
    base=json.loads((OUT/'c/native_F0L_scope2.json').read_text())
    deployment_only={'src/arm_description/launch/gazebo_maixsense_world.launch',
        'src/care_visibility_cdf/scripts/observation_research_trace.py',
        'scripts/run_phase_e_case001_r1_mainline.sh','scripts/wait_for_phase_d_goal.py',
        'scripts/run_phase_c4_4_verified_regime_smoke.sh','scripts/run_and_pack_c5_5_vbc_gcdf_regime.sh'}
    fallback_deltas=[]
    for relative,wanted in base['changed_sources'].items():
        if sha(FROZEN_AVX/relative)!=wanted:raise RuntimeError('Frozen source changed')
        actual=sha(fallback/relative)
        if actual!=wanted:
            if relative not in deployment_only:raise RuntimeError('Unexpected fixture fallback difference')
            fallback_deltas.append(dict(file=relative,sha256=actual,scope='Previously audited private deployment observer/launcher'))
    for p in (tree/'src/care_visibility_cdf/scripts',tree/'src/egocentric_arm_planner/scripts',
              fallback/'src/care_visibility_cdf/scripts',fallback/'src/egocentric_arm_planner/scripts',
              fallback/'src/care_confidence_map/scripts',ROOT/'devel/lib/python3/dist-packages',Path('/opt/ros/noetic/lib/python3/dist-packages')):
        sys.path.append(str(p))
    sys.path.append('/usr/lib/python3/dist-packages')
    os.environ.update(CARE_ETP_BASELINE='true',ROS_PACKAGE_PATH=str(fallback/'src')+':/opt/ros/noetic/share')
    import rospy
    from std_msgs.msg import String
    from etp_native_adapter import selector_class
    from etp_regime_adapter import manager_class
    from c4_4_verified_regime_manager_node import C44VerifiedRegimeManager
    Selector=selector_class(object);Port=Selector.NativePort
    # Preserve the unchanged startup receiver proof. Publishing an incomplete
    # status is required even before arm; it must never claim optical success.
    idle=Selector.__new__(Selector);idle._c47_ready=True
    idle._last_visibility_check_s=0.;idle.visibility_check_rate=10.
    idle_events=[]
    idle._set_acquisition_completion=lambda value:idle_events.append(('complete',value))
    idle._publish_acquisition_summary=lambda rows:idle_events.append(('summary',rows))
    old_time=rospy.Time.now;rospy.Time.now=staticmethod(lambda:rospy.Time.from_sec(10.))
    try:
        idle._update_actual_visibility_completion();idle._update_actual_visibility_completion()
        assert idle_events==[('complete',False),('summary',[])]
    finally:rospy.Time.now=old_time
    # Exercise the real constructor and actual O3 DLL/URDF paths while ROS
    # endpoints and thread starts are inert. This catches interface/type/path
    # failures before spending either of the two native rehearsal attempts.
    fixture=TMP/'checks'/('etp_init_'+version+'_'+str(time.time_ns()));(fixture/'audit').mkdir(parents=True)
    prepared=json.loads((OUT/'windows/c636ra002e2retry1/prepared.json').read_text());save(fixture/'prepared.json',prepared)
    os.environ.update(CARE_ETP_WORLD=str(fallback/'outputs/round25_baseline.world'),CARE_ETP_NATIVE_CACHE=manifest['EtP_native_cache'],
        CARE_ROUND25_WINDOW_DIR=str(fixture),CARE_VISCDF_AUDIT_DIR=str(fixture/'audit'))
    pubs=[];subs=[]
    old_endpoints=[rospy.Publisher,rospy.Subscriber,rospy.Timer,rospy.ServiceProxy,threading.Thread]
    class NoThread:
        def __init__(self,*a,**k):pass
        def start(self):pass
        def is_alive(self):return False
    rospy.Publisher=lambda topic,kind,**k:(pubs.append((topic,kind))or types.SimpleNamespace(publish=lambda m:None))
    rospy.Subscriber=lambda topic,kind,callback,**k:(subs.append((topic,kind))or object())
    rospy.Timer=lambda *a,**k:object();rospy.ServiceProxy=lambda *a,**k:object();threading.Thread=NoThread
    instance=None
    try:
        instance=Port(types.SimpleNamespace(rate=20.,confidence_query_service='/care_planner/confidence_map/query'))
        from std_msgs.msg import Bool
        assert dict(pubs)['/care_planner/local_planner/replan_request']is Bool
        assert dict(subs)['/care_planner/local_planner/candidate_trajectory/audit_context']is String
        assert instance.goal_status.exists()
        assert len(instance.oracle.parts)>0 and instance.oracle.limits.shape==(7,2)
    finally:
        rospy.Publisher,rospy.Subscriber,rospy.Timer,rospy.ServiceProxy,threading.Thread=old_endpoints
        if instance is not None:
            import random_view_online
            random_view_online.runtime_generate=instance.original_runtime_generate
    port=Port.__new__(Port);port.cv=threading.Condition();port.contexts={};port.outcomes={};port.receipt=None
    # Original OcclusionReroute.snapshot explicitly returns None once its
    # >0.5s map age gate expires. It is unavailable, never an empty map.
    stale=Port.__new__(Port);stale.original_goal_reached=lambda:None
    class StaleOwner:
        def snapshot(self):return None,73.
        def candidate_check(self,*a):raise AssertionError('stale geometry must not be queried')
    stale.node=types.SimpleNamespace(_per_sensor_runtime=types.SimpleNamespace(external_occlusion_check=StaleOwner().candidate_check))
    stale.occupied_screen=lambda q,p:np.asarray(p,dtype=float).reshape(-1,3)
    try:stale.occupied_screen(np.zeros(7),None)
    except ValueError as exc:assert 'size 1' in str(exc) and '3' in str(exc)
    else:raise AssertionError('Previous None-to-geometry failure was not reproduced')
    assert stale.filter(np.zeros(7))['reason']=='original_occupied_snapshot_unavailable'
    terminal=Port.__new__(Port);terminal.goal_status=fixture/'native_timeout.json'
    save(terminal.goal_status,dict(goal_reached=False,reason='max_timeout',benchmark_window=dict(valid=True)))
    from etp_native_adapter import NativeWindowEnded
    try:terminal.original_goal_reached()
    except NativeWindowEnded:pass
    else:raise AssertionError('Completed native timeout must end EtP work')
    port.phase='goal';port.pending=dict(phase='goal',stamp_ns=100,token=None)
    safe='result=safe safety_gate=vbc committed=1 raw_candidate_stamp_ns=200 execution_stamp_ns=300'
    port.outcome(String(data=safe));assert port.receipt is None
    port.context(String(data=json.dumps(dict(raw_candidate_stamp_ns='200',repair=False,probe=False))))
    assert port.receipt['accepted']and port.receipt['raw_candidate_stamp_ns']==200
    port.receipt=None;port.phase='exploration';port.pending=dict(phase='exploration',stamp_ns=500,token='care_obs_v1_correct')
    port.context(String(data=json.dumps(dict(raw_candidate_stamp_ns='600',repair=True,probe=False,observation_token='care_obs_v1_wrong'))))
    port.outcome(String(data='result=safe safety_gate=vbc committed=1 raw_candidate_stamp_ns=600 execution_stamp_ns=700'))
    assert port.receipt is None
    port.context(String(data=json.dumps(dict(raw_candidate_stamp_ns='400',repair=True,observation_token='care_obs_v1_correct'))))
    port.outcome(String(data='result=safe safety_gate=vbc committed=1 raw_candidate_stamp_ns=400 execution_stamp_ns=700'))
    assert port.receipt is None
    port.context(String(data=json.dumps(dict(raw_candidate_stamp_ns='800',repair=True,observation_token='care_obs_v1_correct'))))
    port.outcome(String(data='result=unsafe safety_gate=vbc committed=0 raw_candidate_stamp_ns=800'))
    assert port.receipt['accepted']is False
    Manager=manager_class(C44VerifiedRegimeManager)
    inherited=['_transition_locked','_timer_cb','_execution_summary_cb','_drain_execution_audits_locked','_candidate_outcome_cb','_tracker_summary_cb']
    assert all(getattr(Manager,name)is getattr(C44VerifiedRegimeManager,name)for name in inherited)
    calls=[]
    class Dummy:
        NORMAL='NORMAL';REPAIR='REPAIR';PROBE_NORMAL='PROBE'
        def _transition_locked(self,state,reason,now):self.state=state;calls.append((state,reason))
        @staticmethod
        def _fresh(stamp,now,bound):return 0<=(now-stamp).to_sec()<=bound
    Mode=manager_class(Dummy);m=Mode.__new__(Mode)
    m._lock=threading.RLock();m._etp_phase=None;m._etp_stamp=None;m._etp_sequence=0;m.input_timeout=.25
    m.execution_last_unsafe=False;m.vbc_unsafe_execution_stamp_ns=0;m.tracker_execution_stamp_ns=1;m.execution_ready=True;m.state='NORMAL'
    replies=[];m._etp_reply=types.SimpleNamespace(publish=lambda value:replies.append(json.loads(value.data)))
    old=rospy.Time.now;rospy.Time.now=staticmethod(lambda:rospy.Time.from_sec(10.))
    try:
        m._etp_request(String(data=json.dumps(dict(sequence=1,phase='exploration',stamp_ns=10_000_000_000))))
        assert m.state=='REPAIR'and replies[-1]['accepted']
        m.execution_last_unsafe=True
        m._etp_request(String(data=json.dumps(dict(sequence=2,phase='goal',stamp_ns=10_000_000_000))))
        assert m.state=='REPAIR'and not replies[-1]['accepted']
        m.execution_last_unsafe=False;m._etp_phase='goal';m._etp_stamp=rospy.Time.now();m.state='NORMAL'
        m._transition_locked('REPAIR','execution_committed_unsafe',rospy.Time.now())
        assert m.state=='REPAIR'
        before=len(calls)
        m._etp_request(String(data=json.dumps(dict(sequence=3,phase='goal',stamp_ns=9_000_000_000))))
        assert len(calls)==before
    finally:rospy.Time.now=old
    os.environ['CARE_ETP_BASELINE']='false'
    try:manager_class(Dummy)
    except RuntimeError:pass
    else:raise RuntimeError('EtP should be default off')
    save(OUT/'ETP/checks'/(version+'_adapters.json'),dict(passed=True,default_off=True,
        verdict_before_context_bound=True,wrong_target_ignored=True,old_candidate_ignored=True,
        original_execution_safety_methods_inherited=inherited,execution_unsafe_wins=True,
        stale_phase_rejected=True,mode_ack_denies_unsafe_task=True,new_physical_trials=0,
        actual_constructor_with_inert_ROS=True,native_Bool_replan_schema=True,actual_oracle_paths_loaded=True,
        original_periodic_incomplete_readiness_preserved=True,no_optical_success_fabricated=True,
        stale_original_snapshot_None_reproduced_and_rejected=True,native_timeout_stops_candidate_work=True,
        manifest_sha256=sha(build['manifest']),
        fixture_dependency_deployment_deltas=fallback_deltas,
        limitations='No native ROS round-trip/window tested. This does not qualify EtP for a task.'))
    print('EtP adapter fixtures PASS; native rehearsal still required',flush=True)


if __name__=='__main__':
    from host_control import paused_GEN
    p=argparse.ArgumentParser();p.add_argument('version');a=p.parse_args()
    with paused_GEN('Offline EtP adapter ownership/interval fixtures; no Gazebo'):
        with allocation('EtP nonphysical adapter fixtures'):run(a.version)

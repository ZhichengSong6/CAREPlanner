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
    prepared=json.loads((OUT.parent/'viscdf_round26/windows/c636ra002e2retry1/prepared.json').read_text());save(fixture/'prepared.json',prepared)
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
        assert dict(subs)['/care_planner/local_planner/observation_candidate_identity']is String
        assert instance.goal_status.exists()
        assert len(instance.oracle.parts)>0 and instance.oracle.limits.shape==(7,2)
    finally:
        rospy.Publisher,rospy.Subscriber,rospy.Timer,rospy.ServiceProxy,threading.Thread=old_endpoints
        if instance is not None:
            import random_view_online
            random_view_online.runtime_generate=instance.original_runtime_generate
    port=Port.__new__(Port);port.cv=threading.Condition();port.contexts={};port.outcomes={};port.receipt=None
    # Selection uses the decision-start snapshot, not a later live callback.
    stale=Port.__new__(Port);stale.original_goal_reached=lambda:None
    stale.check_cancel=lambda:None
    class StaleOwner:
        def snapshot(self):raise AssertionError('No live map permitted during fixed-snapshot decision')
        def candidate_check(self,*a):return self.snapshot()[0]
    stale.filter_runtime=types.SimpleNamespace(external_occlusion_check=StaleOwner().candidate_check)
    stale.occupied=np.array([[.1,.2,.3]]);stale.occupied.flags.writeable=False
    stale.occupied_screen=lambda q,p:False if p is stale.occupied else (_ for _ in()).throw(AssertionError('Wrong snapshot'))
    assert stale.filter(np.zeros(7))['reason']=='original_known_occupied_screen'
    # Exercise the actual snapshot constructor and its cloned original filter.
    fixed=Port.__new__(Port);fixed.check_cancel=lambda:None
    fixed.policy=types.SimpleNamespace(sequence=0);fixed.log_path=fixture/'audit/fixed.jsonl'
    owner=StaleOwner();fixed.node=types.SimpleNamespace(_per_sensor_runtime=types.SimpleNamespace(external_occlusion_check=owner.candidate_check))
    count=38*38*23;confidence=np.ones(count);confidence[:3]=0.;occupancy=np.zeros(count);occupancy[4]=1.
    reply=types.SimpleNamespace(valid=True,clock_fault=False,frame='base_link',grid_size=[38,38,23],resolution=.05,
        snapshot_stamp=rospy.Time.from_sec(50.),map_update_stamp=rospy.Time.from_sec(49.9),
        instance='fixture-map',epoch=2,revision=17,inside_map=np.ones(count),confidence_now=confidence,occupancy=occupancy)
    fixed.query=lambda request:reply
    old=rospy.Time.now;rospy.Time.now=staticmethod(lambda:rospy.Time.from_sec(50.))
    try:fixed.snapshot()
    finally:rospy.Time.now=old
    assert fixed.map_identity['revision']==17 and len(fixed.unknown)==3 and len(fixed.occupied)==1
    assert not fixed.unknown.flags.writeable and not fixed.occupied.flags.writeable
    assert np.array_equal(fixed.filter_runtime.external_occlusion_check(None),fixed.occupied)
    assert owner.snapshot.__func__ is StaleOwner.snapshot
    # Cancel immediately after the first evaluated candidate, before a second.
    from etp_policy import EtPPolicy
    policy=EtPPolicy([[-1.,1.]]*7);events=[];policy.audit_event=events.append;checks=[]
    class Cancelled(Exception):pass
    def cancel():
        checks.append(True)
        if len(checks)>1:raise Cancelled()
    policy.check_cancel=cancel
    try:policy.decide(np.zeros(7),lambda:1.,'fixture',lambda:dict(accepted=False),lambda q:dict(accepted=True),lambda q,m:1,lambda q:dict(accepted=False),lambda q:False)
    except Cancelled:pass
    else:raise AssertionError('Cancellation was ignored')
    assert sum(e['kind']=='candidate_completed'for e in events)==1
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
    port.receipt=None;port.phase='exploration';port.pending=dict(phase='exploration',stamp_ns=500,token='care_obs_v1_correct',published_binding_verified=True)
    port.context(String(data=json.dumps(dict(raw_candidate_stamp_ns='600',repair=True,probe=False,observation_token='care_obs_v1_wrong'))))
    port.outcome(String(data='result=safe safety_gate=vbc committed=1 raw_candidate_stamp_ns=600 execution_stamp_ns=700'))
    assert port.receipt is None
    port.context(String(data=json.dumps(dict(raw_candidate_stamp_ns='400',repair=True,observation_token='care_obs_v1_correct'))))
    port.outcome(String(data='result=safe safety_gate=vbc committed=1 raw_candidate_stamp_ns=400 execution_stamp_ns=700'))
    assert port.receipt is None
    port.context(String(data=json.dumps(dict(raw_candidate_stamp_ns='800',repair=True,observation_token='care_obs_v1_correct'))))
    port.outcome(String(data='result=unsafe safety_gate=vbc committed=0 raw_candidate_stamp_ns=800'))
    assert port.receipt['accepted']is False
    # Real native identity/outcome pair from the closed v10 rehearsal: the
    # optional detailed audit-context topic was not published in that mode.
    run=ROOT/'.runtime_tmp/c637etp010e1retry1/baseline/fixed/runtime/outputs/c5_5_vbc_gcdf_regime/phase_e_goal_010_live_c637etp010e1retry1/run'
    ids={}
    for line in (run/'observation_candidate_identity.csv').read_text().splitlines()[1:]:
        text=line.split(',',1)[1];fields=Port.tokens(text)
        if fields.get('observation_token','none')!='none':ids[int(fields['raw_candidate_stamp_ns'])]=(text,fields)
    pair=None
    for line in(run/'verification_outcome.csv').read_text().splitlines()[1:]:
        text=line.split(',',1)[1];fields=Port.tokens(text);raw=int(fields.get('raw_candidate_stamp_ns',0))
        if raw in ids and fields.get('result')=='safe'and fields.get('committed')=='1':pair=(raw,ids[raw],text);break
    assert pair is not None
    raw,(identity,fields),outcome=pair
    port.phase='exploration';port.pending=dict(phase='exploration',stamp_ns=raw-1,token=fields['observation_token'],published_binding_verified=True);port.receipt=None
    port.identity(String(data=identity));port.outcome(String(data=outcome))
    assert port.receipt['accepted']and port.receipt['native_candidate_identity']['actual_native_identity']==identity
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
        decision_start_occupied_snapshot_used_without_live_callback=True,native_timeout_stops_candidate_work=True,
        actual_snapshot_array_immutable=True,cloned_filter_same_snapshot=True,candidate_cancellation_checked=True,
        real_closed_native_identity_and_commit_replay=True,
        manifest_sha256=sha(build['manifest']),
        fixture_dependency_deployment_deltas=fallback_deltas,
        limitations='No native ROS round-trip/window tested. This does not qualify EtP for a task.'))
    print('EtP adapter fixtures PASS; native rehearsal still required',flush=True)


if __name__=='__main__':
    from host_control import paused_GEN
    p=argparse.ArgumentParser();p.add_argument('version');a=p.parse_args()
    with paused_GEN('Offline EtP adapter ownership/interval fixtures; no Gazebo'):
        with allocation('EtP nonphysical adapter fixtures'):run(a.version)

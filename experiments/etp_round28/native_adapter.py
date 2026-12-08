"""EtP observation proposer using existing F0 publishers and actual outcomes.

Unenrolled implementation: native overlay audit and R-EtP are still required.
No actuator, confidence-map update, safety-hold or optical-success publisher.
"""
import copy,hashlib,json,os,re,threading,time
from pathlib import Path
import numpy as np

class NativeWindowEnded(Exception):pass
class NativeGoalReached(Exception):
    def __init__(self,evidence):self.evidence=evidence


def selector_class(original):
    if os.environ.get('CARE_ETP_BASELINE','false')!='true':raise RuntimeError('EtP is default off')
    import rospy
    from std_msgs.msg import Bool,String
    from vbc_multi_deadline_obligation_impl import AccumulatedMultiDeadlineWaypointNode
    from observation_event_trace import observation_token

    class EtPSelector(original):
        def __init__(self):
            self._etp_driver=None
            super().__init__()
            # Candidate refresh is a selection policy. Fixed EtP options are
            # not replaced by a learned refresh or an F0 blocker search.
            self._activation_refresh=None
            self._etp_driver=NativePort(self)

        def _process_new_active_set(self):
            # Keep raw blocker reception/audits intact; it does not choose an
            # EtP goal. Native full-map signoff still checks every trajectory.
            return

        def _update_actual_visibility_completion(self):
            # Arrival/10s ends an exploration option, not a visibility proof.
            # Keep original live readiness edges, always incomplete. No optical
            # success/FREE event is inferred from an EtP arrival or timeout.
            if not self._c47_ready:return
            now_s=rospy.Time.now().to_sec()
            if now_s-self._last_visibility_check_s<1./self.visibility_check_rate:return
            self._last_visibility_check_s=now_s
            self._set_acquisition_completion(False)
            self._publish_acquisition_summary([])

        def _ordered_obligations(self):
            lock=getattr(self,'_obligation_lock',None)
            if lock is None:return []
            with lock:return [dict(r)for r in self._obligations]

    class NativePort:
        def __init__(self,node):
            from etp_policy import EtPPolicy
            from a1_oracle import Oracle
            from oracle_gain import OracleGain
            from care_confidence_map.srv import QueryConfidenceSnapshot
            self.node=node;self.oracle=Oracle();self.gain=OracleGain(self.oracle,os.environ['CARE_ETP_WORLD'])
            self.policy=EtPPolicy(self.oracle.limits);self.cv=threading.Condition();self.pending=None
            self.phase=None;self.sequence=0;self.contexts={};self.receipt=None;self.phase_reply=None;self.outcomes={}
            self.unknown=None;self.map_identity=None;self.candidate_data={}
            self.log_path=Path(os.environ['CARE_VISCDF_AUDIT_DIR'])/'etp_decisions.jsonl'
            self.event_path=self.log_path.with_name('etp_progress.jsonl');self.event_lock=threading.Lock();self.event_sequence=0
            self.worker_status='waiting_arm';self.decision_open=False
            self.closed=threading.Event();self.ray_wall_s=0.
            self.policy.audit_event=self.progress
            self.policy.check_cancel=self.check_cancel
            self.gain.check_cancel=self.check_cancel
            rospy.on_shutdown(self.close)
            record=json.loads((Path(os.environ['CARE_ROUND25_WINDOW_DIR'])/'prepared.json').read_text())
            runtime=Path(record['folder'])/'baseline/fixed/runtime'
            self.goal_status=runtime/'outputs/c5_5_vbc_gcdf_regime'/('phase_e_goal_'+record['window']['case']+'_live_'+record['tag'])/'run/goal_stop_status.json'
            self.query=rospy.ServiceProxy(node.confidence_query_service+'_snapshot',QueryConfidenceSnapshot)
            self.phase_pub=rospy.Publisher('/care_planner/etp/phase_request',String,queue_size=4)
            self.replan_pub=rospy.Publisher('/care_planner/local_planner/replan_request',Bool,queue_size=4)
            self.subs=[rospy.Subscriber('/care_planner/local_planner/observation_candidate_identity',String,self.identity,queue_size=100),
                rospy.Subscriber('/care_planner/verification_outcome',String,self.outcome,queue_size=100),
                rospy.Subscriber('/care_planner/local_planner/summary',String,self.local_summary,queue_size=100),
                rospy.Subscriber('/care_planner/etp/phase_reply',String,self.mode_reply,queue_size=4)]
            self.phase_timer=rospy.Timer(rospy.Duration(1./node.rate),self.refresh_phase)
            # Reuse the original compatibility metadata builder, but only in
            # this EtP process and with a previously filtered fixed candidate.
            import random_view_online
            self.original_runtime_generate=random_view_online.runtime_generate
            random_view_online.runtime_generate=self.fixed_candidate_metadata
            self.thread=threading.Thread(target=self.loop,daemon=True);self.thread.start()

        def close(self):
            self.closed.set();self.phase=None
            with self.cv:self.cv.notify_all()

        def check_cancel(self):
            if self.closed.is_set() or rospy.is_shutdown():raise NativeWindowEnded()
            self.original_goal_reached()

        @staticmethod
        def tokens(text):return dict(re.findall(r'([A-Za-z0-9_]+)=([^\s]+)',text))

        def progress(self,event):
            with self.event_lock:
                self.event_sequence+=1
                row=dict(event,event_sequence=self.event_sequence,pid=os.getpid(),ros_ns=rospy.Time.now().to_nsec(),monotonic_ns=time.monotonic_ns())
                with self.event_path.open('a')as f:f.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')

        def original_goal_reached(self):
            if not self.goal_status.exists():return
            raw=self.goal_status.read_bytes()
            try:row=json.loads(raw)
            except ValueError:return
            lo=row.get('goal_hold_start_ros_ns');hi=row.get('goal_hold_end_ros_ns')
            if row.get('goal_reached')is True and type(lo)is int and type(hi)is int and hi-lo>=100_000_000:
                raise NativeGoalReached(dict(file=str(self.goal_status),sha256=hashlib.sha256(raw).hexdigest(),
                    goal_hold_start_ros_ns=lo,goal_hold_end_ros_ns=hi,source='Original unmodified goal watcher; no EtP goal event fabricated'))
            if row.get('reason')=='max_timeout' and row.get('benchmark_window',{}).get('valid')is True:
                raise NativeWindowEnded()

        def refresh_phase(self,event):
            if self.closed.is_set() or rospy.is_shutdown():return
            worker=getattr(self,'thread',None)
            self.progress(dict(kind='actor_heartbeat',sequence=self.policy.sequence,worker_status=self.worker_status,
                worker_thread_alive=bool(worker is not None and worker.is_alive())))
            if self.phase is not None and self.phase_reply is None:
                self.phase_pub.publish(String(data=json.dumps(dict(sequence=self.sequence,phase=self.phase,stamp_ns=rospy.Time.now().to_nsec()))))

        def mode_reply(self,message):
            try:r=json.loads(message.data)
            except ValueError:return
            with self.cv:
                if r.get('sequence')==self.sequence and r.get('phase')==self.phase:
                    first=self.phase_reply is None
                    self.phase_reply=r
                    if first:self.progress(dict(kind='native_phase_reply',sequence=self.policy.sequence,receipt=r))
                    self.cv.notify_all()

        def context(self,message):
            try:r=json.loads(message.data);raw=int(r['raw_candidate_stamp_ns'])
            except (ValueError,KeyError,TypeError):return
            with self.cv:
                self.contexts[raw]=r
                while len(self.contexts)>1000:self.contexts.pop(next(iter(self.contexts)))
                if raw in self.outcomes:self._consume_outcome(raw,self.outcomes[raw])

        def identity(self,message):
            r=self.tokens(message.data)
            try:raw=int(r['raw_candidate_stamp_ns']);token=r['observation_token']
            except (KeyError,ValueError,TypeError):return
            with self.cv:
                self.contexts[raw]=dict(raw_candidate_stamp_ns=raw,observation_token=token,
                    source='native_always_published_observation_identity',actual_native_identity=message.data)
                while len(self.contexts)>1000:self.contexts.pop(next(iter(self.contexts)))
                if raw in self.outcomes:self._consume_outcome(raw,self.outcomes[raw])

        def matches(self,raw):
            context=self.contexts.get(raw);request=self.pending
            if not context or not request or raw<request['stamp_ns']:return False
            if request['phase']=='exploration':
                return (request.get('published_binding_verified')is True and request.get('token')is not None
                    and context.get('observation_token')==request['token'])
            if context.get('source')=='native_always_published_observation_identity':
                return (context.get('observation_token')=='none' and self.phase_reply is not None and
                    self.phase_reply.get('accepted')is True and self.phase_reply.get('state')=='NORMAL')
            return not context.get('repair')and not context.get('probe')

        def outcome(self,message):
            r=self.tokens(message.data)
            try:raw=int(r.get('raw_candidate_stamp_ns',0))
            except ValueError:return
            with self.cv:
                self.outcomes[raw]=message.data
                while len(self.outcomes)>1000:self.outcomes.pop(next(iter(self.outcomes)))
                self._consume_outcome(raw,message.data)

        def _consume_outcome(self,raw,text):
            if self.receipt is not None or not self.matches(raw):return
            r=self.tokens(text)
            positive=r.get('result')=='safe'and r.get('safety_gate')=='vbc'and r.get('committed')=='1'
            if positive and self.pending['phase']=='goal'and self.contexts[raw].get('source')=='native_always_published_observation_identity':
                positive=r.get('verification_view')=='full_horizon'
            negative=r.get('result')in('unsafe','timeout','error')and r.get('committed')=='0'
            if positive or negative:
                self.receipt=dict(accepted=positive,signoff_identity=r,motion_authorized=positive,
                    actual_native_outcome=text,raw_candidate_stamp_ns=raw,native_candidate_identity=self.contexts[raw])
                self.cv.notify_all()

        def local_summary(self,message):
            r=self.tokens(message.data)
            with self.cv:
                if not self.pending or self.receipt is not None:return
                if rospy.Time.now().to_nsec()<self.pending['stamp_ns']:return
                matching=(r.get('repair')=='0'and r.get('probe')=='0')if self.phase=='goal'else r.get('observation_token')==self.pending['token']
                # A native solver terminal failure is an unsuccessful route
                # attempt, never an execution or admission certificate.
                fresh_query=int(r.get('query_ros_time_ns','0'))>=self.pending['stamp_ns']
                if matching and fresh_query and not self.pending.get('native_context_logged'):
                    self.pending['native_context_logged']=True
                    self.progress(dict(kind='native_plan_context',sequence=self.policy.sequence,
                        native_option_sequence=self.sequence,fields={k:r.get(k)for k in('event','plan_seq','mode_epoch','query_stamp_ns','query_ros_time_ns','repair','probe','observation_token')}))
                if matching and fresh_query and r.get('event','').startswith('aborted_'):
                    self.receipt=dict(accepted=False,reason='native_solver_terminal_failure',native_summary=message.data,motion_authorized=False)
                    self.cv.notify_all()

        def snapshot(self):
            self.check_cancel()
            from care_confidence_map.srv import QueryConfidenceSnapshotRequest
            from geometry_msgs.msg import Point
            shape=(38,38,23);grid=np.indices(shape).reshape(3,-1).T*.05+[-.95,-.95,0.]
            request=QueryConfidenceSnapshotRequest(points=[Point(*p)for p in grid],minimum_confidence=.5,horizon_s=0.)
            reply=self.query(request)
            if not reply.valid or reply.clock_fault or reply.frame!='base_link' or tuple(reply.grid_size)!=shape:
                raise RuntimeError('Invalid actual map snapshot')
            delivery_age=(rospy.Time.now()-reply.snapshot_stamp).to_sec()
            if reply.resolution!=.05 or not np.isfinite(delivery_age)or delivery_age<0:
                raise RuntimeError('Future/different native map')
            confidence=np.asarray(reply.confidence_now);occupied=np.asarray(reply.occupancy)
            if len(confidence)!=len(grid)or len(occupied)!=len(grid)or not np.isfinite(confidence).all()or not np.isfinite(occupied).all():
                raise RuntimeError('Incomplete actual map snapshot')
            unknown=np.asarray(reply.inside_map).astype(bool)&(confidence<.5)&(occupied<=.5)
            self.unknown=grid[unknown].copy();self.unknown.flags.writeable=False
            self.occupied=grid[np.asarray(reply.inside_map).astype(bool)&(occupied>.5)].copy();self.occupied.flags.writeable=False
            self.map_identity=dict(instance=reply.instance,epoch=int(reply.epoch),revision=int(reply.revision),
                snapshot_stamp_ns=reply.snapshot_stamp.to_nsec(),map_update_stamp_ns=reply.map_update_stamp.to_nsec(),consumed_ros_ns=rospy.Time.now().to_nsec())
            self.map_identity['snapshot_delivery_age_sim_s']=float(delivery_age)
            self.map_identity.update(unknown_count=len(self.unknown),occupied_count=len(self.occupied),
                unknown_sha256=hashlib.sha256(self.unknown.tobytes()).hexdigest(),occupied_sha256=hashlib.sha256(self.occupied.tobytes()).hexdigest())
            runtime=self.node._per_sensor_runtime
            self.filter_runtime=copy.copy(runtime)
            checker=getattr(runtime,'external_occlusion_check',None);owner=getattr(checker,'__self__',None)
            if owner is None:raise RuntimeError('Original occupied filter owner unavailable')
            frozen_owner=copy.copy(owner)
            frozen_owner.snapshot=lambda:(self.occupied,float(reply.snapshot_stamp.to_sec()))
            self.filter_runtime.external_occlusion_check=frozen_owner.candidate_check
            np.savez(self.log_path.with_name('etp_snapshot_'+str(self.policy.sequence+1)+'.npz'),
                unknown=self.unknown,occupied=self.occupied,map_identity=json.dumps(self.map_identity))
            self.candidate_data={}

        def filter(self,q):
            self.check_cancel()
            from random_view_search import point_passes,KnownOccupiedScreen
            from validate_visibility_oracle import fk_transform,sensor_margin,DEFAULT_JOINT_NAMES
            runtime=self.filter_runtime
            if not hasattr(self,'occupied_screen'):self.occupied_screen=KnownOccupiedScreen(runtime)
            if not self.occupied_screen(q,self.occupied):return dict(accepted=False,reason='original_known_occupied_screen')
            began=time.perf_counter();labels=self.gain.labels(q,self.unknown);ray_s=time.perf_counter()-began;self.ray_wall_s+=ray_s
            G=int(labels.any(axis=1).sum());qmap=dict(zip(DEFAULT_JOINT_NAMES,q));geometry=None
            for sid in range(8):
                ids=np.flatnonzero(labels[:,sid])
                if not len(ids):continue
                frame=fk_transform(runtime.sensor_chains[sid],qmap)
                for index in ids:
                    self.check_cancel()
                    point=self.unknown[index][None]
                    if sensor_margin(point[0],frame,runtime.nom_hfov,runtime.nom_vfov,runtime.nom_z_min,runtime.nom_z_max)[0]<0:continue
                    geometry=runtime._candidate_geometry(point,q,sid)
                    if geometry['accepted']:
                        self.candidate_data[tuple(q)]=dict(G=G,point=point,sensor=sid,geometry=geometry)
                        return dict(accepted=True,sensor=sid,witness=point[0].tolist(),native_filter_receipt=geometry.get('audit_filter_receipt'),
                            ray_wall_s=ray_s,map_identity=self.map_identity,scope='Decision-start frozen map, global UNKNOWN witness; not a task-blocking cell')
            return dict(accepted=False,reason='no_original_filter_accepted_global_UNKNOWN_witness',O3_gain=G,ray_wall_s=ray_s,map_identity=self.map_identity)

        def fixed_candidate_metadata(self,runtime,points,q_zero,branch_seed=None):
            from validate_visibility_oracle import DEFAULT_SENSOR_FRAMES
            row=self.fixed;sid=row['sensor'];q=row['q'];g=row['geometry']
            if not np.array_equal(points,row['point']):raise RuntimeError('EtP witness binding changed')
            return dict(enabled=True,accepted=True,selected_sensor_id=sid,selected_sensor_frame=DEFAULT_SENSOR_FRAMES[sid],
                selected_rank=row['rank'],selected_q_vis=q.tolist(),selected_joint_mask=[1.]*7,
                selected_filter_receipt=g['audit_filter_receipt'],ranking=[sid],rejected_sensor_ids=[],
                attempts=[dict(sensor_id=sid,q_candidate=q.tolist(),geometry=g)],compute_ms=0.,config=dict(EtP=True),
                visibility_backend='EtP_O3_gain',value_kind='non_neural_native_filter_witness')

        def bind_published_target(self,published,q,region):
            if (not published or not np.array_equal(np.asarray(published['q_vis']),q)
                or published.get('region_token')!=region):return False
            with self.cv:
                self.pending.update(token=published['observation_token'],published_binding_verified=True,
                    published_q=np.asarray(published['q_vis']).tolist(),published_region=region)
                for raw in sorted(self.outcomes):self._consume_outcome(raw,self.outcomes[raw])
            return True

        def await_receipt(self,limit,token):
            deadline=time.monotonic()+limit
            with self.cv:
                while not rospy.is_shutdown()and self.receipt is None:
                    self.check_cancel()
                    remaining=deadline-time.monotonic()
                    if remaining<=0:
                        self.receipt=dict(accepted=False,reason='native_signoff_receipt_timeout',motion_authorized=False,
                            request_sequence=self.sequence,wait_limit_wall_s=limit)
                        self.progress(dict(kind='native_receipt_timeout',sequence=self.policy.sequence,
                            native_option_sequence=self.sequence,observation_token=token,wait_limit_wall_s=limit))
                        break
                    if self.phase_reply is not None and not self.phase_reply['accepted']:
                        self.receipt=dict(accepted=False,reason='native_regime_declined_option',mode_reply=self.phase_reply);break
                    self.cv.wait(min(.05,remaining))
                if self.receipt is None:raise NativeWindowEnded()
                result=self.receipt;self.pending=None
            return result

        def signed_option(self,candidate=None):
            self.check_cancel()
            node=self.node
            with node._schedule_publish_lock,node._obligation_lock:
                previous=[dict(r)for r in node._obligations]
                node._obligations=[];node._repair_stack=[]
                if candidate is not None:
                    q=np.asarray(candidate['q']);data=self.candidate_data[tuple(q)]
                    self.fixed=dict(data,q=q,rank=1)
                    with node._lock:trajectory,received,source=node._preferred_trajectory_locked()
                    if trajectory is None:return dict(accepted=False,reason='native_reference_missing')
                    region=dict(points=data['point'],centroid=data['point'][0],keys=tuple(node._cell_key(p)for p in data['point']))
                    epoch=trajectory.header.stamp.to_sec()
                    if epoch<=0:epoch=received.to_sec()if received is not None else rospy.Time.now().to_sec()
                    # The original metadata builder subtracts the reference
                    # epoch and its existing safety margin. Keep that real
                    # epoch while giving this newly chosen option a fresh10s
                    # steering deadline; never reuse an expired old deadline.
                    sweep=rospy.Time.now().to_sec()-epoch+10.+node.safety_margin_s
                    ob=AccumulatedMultiDeadlineWaypointNode._generate_new_obligation(node,region,trajectory,sweep,received,'EtP_global_UNKNOWN_gain')
                    node._obligations=[ob];node._repair_stack=[ob['id']];token=None
                else:token=None
            self.sequence+=1;self.phase='goal'if candidate is None else'exploration';self.phase_reply=None
            with self.cv:
                self.receipt=None;self.pending=dict(phase=self.phase,stamp_ns=rospy.Time.now().to_nsec(),token=token,
                    request_sequence=self.sequence,published_binding_verified=False)
            from etp_receipt_rules import WAIT_LIMIT_WALL_S,RULE_SHA256
            with node._schedule_publish_lock:
                node._publish_schedule()
                if candidate is not None:
                    from observation_event_trace import observation_region_token
                    published=copy.deepcopy(getattr(node,'_trace_published_target',None))
                    if not self.bind_published_target(published,q,observation_region_token(ob)):
                        with self.cv:self.pending=None
                        return dict(accepted=False,reason='published_target_differs_from_submitted_candidate',motion_authorized=False)
                    token=published['observation_token']
            self.refresh_phase(None)
            self.progress(dict(kind='native_replan_requested',sequence=self.policy.sequence,native_option_sequence=self.sequence,
                phase=self.phase,observation_token=token,request_stamp_ns=self.pending['stamp_ns'],
                published_q=self.pending.get('published_q'),published_region=self.pending.get('published_region'),
                receipt_rule_sha256=RULE_SHA256,wait_limit_wall_s=WAIT_LIMIT_WALL_S))
            self.replan_pub.publish(Bool(data=True))
            result=self.await_receipt(WAIT_LIMIT_WALL_S,token)
            active=self.policy.active
            can_resume=bool(active is not None and rospy.Time.now().to_sec()-active['accepted_sim_s']<10. and
                np.max(abs(self.node._latest_measured_q-np.asarray(active['q'])))>.05)
            if candidate is None and not result['accepted']and previous and can_resume:
                # A failed task probe does not erase the active exploration
                # target or reset its10s clock. Native replanning/signoff still
                # gates any resumed motion under the new scheduling epoch.
                with node._schedule_publish_lock,node._obligation_lock:
                    node._obligations=previous;node._repair_stack=[r['id']for r in previous]
                self.sequence+=1;self.phase='exploration';self.phase_reply=None;self.refresh_phase(None);node._publish_schedule()
            return result

        def clear_exploration_proposal(self):
            with self.node._schedule_publish_lock,self.node._obligation_lock:
                self.node._obligations=[];self.node._repair_stack=[]
            self.node._publish_schedule();self.node._publish_state()

        def loop(self):
            from std_msgs.msg import Bool
            journal=Path(os.environ['CARE_ROUND25_WINDOW_DIR'])/'arm_events.jsonl'
            decision_started=time.perf_counter_ns()
            try:
                while not rospy.is_shutdown():
                    self.original_goal_reached()
                    if journal.exists()and any(json.loads(l).get('event')=='arm_emitted'for l in journal.read_text().splitlines()):break
                    time.sleep(.05)
                self.worker_status='running'
                while not rospy.is_shutdown():
                    self.original_goal_reached()
                    measured=self.node._activation_measured_state
                    if measured is None or not 0<=rospy.Time.now().to_sec()-measured[2]<=.15:
                        time.sleep(.01);continue
                    decision_started=time.perf_counter_ns();decision_wall_start=time.time_ns();self.ray_wall_s=0.;self.snapshot();q=measured[0].copy()
                    self.decision_open=True
                    result=self.policy.decide(q,lambda:rospy.Time.now().to_sec(),self.map_identity,
                        self.signed_option,self.filter,lambda pose,m:self.candidate_data[tuple(pose)]['G'],self.signed_option,
                        lambda target:np.max(abs(self.node._latest_measured_q-np.asarray(target)))<=.05)
                    if result['action']in('exploration_exhausted_hold','no_signed_exploration_hold'):
                        self.clear_exploration_proposal()
                    if not self.policy.active and not result['action']=='execute_signed_goal':self.phase=None
                    result['policy_wall_s']=result['wall_s'];result['wall_s']=(time.perf_counter_ns()-decision_started)/1e9
                    active=result.get('active')or{}
                    result.update(start_wall_ns=decision_wall_start,end_wall_ns=time.time_ns(),ray_wall_s=self.ray_wall_s,
                        evaluated_candidates=sum(len(b['candidates'])for b in result['candidate_batches']),
                        selected_view=active.get('q'),selected_gain=active.get('G'),complete=True)
                    with self.log_path.open('a')as f:f.write(json.dumps(result,separators=(',',':'),allow_nan=False)+'\n')
                    self.decision_open=False
                    rospy.sleep(1./self.node.rate)
            except NativeGoalReached as exc:
                self.worker_status='native_goal_reached'
                self.close()
                self.progress(dict(kind='original_goal_reached',sequence=self.policy.sequence,evidence=exc.evidence,terminal_only=not self.decision_open))
                with self.log_path.open('a')as f:f.write(json.dumps(dict(action='native_goal_reached',complete=True,
                    sequence=self.policy.sequence,terminal_only=not self.decision_open,native_watch_evidence=exc.evidence,wall_s=(time.perf_counter_ns()-decision_started)/1e9))+'\n')
            except (NativeWindowEnded,rospy.ROSInterruptException):
                self.worker_status='window_closed'
                self.close()
                self.progress(dict(kind='window_end_right_censor',sequence=self.policy.sequence,
                    terminal_only=not self.decision_open,
                    scope='Natural window end; all completed candidate/filter/gain/signoff events remain recorded. Outstanding work is not assigned a fabricated value.'))
            except Exception as exc:
                self.worker_status='failed'
                self.phase=None
                marker=Path(os.environ['CARE_ROUND25_WINDOW_DIR'])/'diagnostic_abort.json'
                try:
                    with marker.open('x')as f:
                        json.dump(dict(reason='EtP_actor_exception',error=repr(exc),diagnostic_abort=True,
                            event_sim_ns=rospy.Time.now().to_nsec(),source='EtP decision actor; original external supervisor handles stop'),f)
                        f.flush();os.fsync(f.fileno())
                except FileExistsError:pass
                with self.log_path.open('a')as f:f.write(json.dumps(dict(error=repr(exc),complete=False,ros_ns=rospy.Time.now().to_nsec()))+'\n')
                rospy.logerr('EtP incomplete decision retained: %s',exc)

    EtPSelector.NativePort=NativePort
    return EtPSelector

"""Bounded replacement lease; inference never holds publication/owner locks.

Produces a steering pose only. The existing fresh-state QP and execution
checks still decide whether any prefix of the motion can be committed.
"""
import time
import os
from task_deadlines import task_now, simulation_deadlines, grant_remaining
from contextlib import nullcontext
import numpy as np
from candidate_replacement_runtime import (
    CandidateReplacement, PLANNER_TARGET_REPLACEMENT_REASONS,
    high_witness_sensor_preference, sensor_mount_group_id)
from observation_identity import observation_region_token, observation_target_state
from proposal_contract import local_contract_enabled, local_step_geometry, publication_fields


def remaining_points(points, token, region, feedback, now):
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    if (feedback is not None and feedback['token'] == token and
            feedback['region'] == region and 0 <= now-feedback['query_time'] <= .5 and
            np.array_equal(feedback['points'], points) and
            len(feedback['point_seen']) == len(points)):
        return points[~np.asarray(feedback['point_seen'], dtype=bool)].copy()
    return points.copy()


class ReplacementExecution(CandidateReplacement):
    def __init__(self, *args):
        super().__init__(*args)
        self.inflight = None
        self.grant_dispatch = self.dedicated_tick and os.environ.get('CARE_REPLACEMENT_GRANT_DISPATCH') == 'true'

    def receive(self, text):
        chain = getattr(self, 'local_chain', None)
        if chain is not None and chain.event(text):
            return
        if self.grant_dispatch:
            # Count contention from the transport callback entry. Reading a seed
            # or renewing an exact grant never needs the schedule publisher.
            wall = time.monotonic()
            received = self.now(), wall
            with self.lock:
                if super().receive(text, received=received):
                    self._dispatch_received(self.pending, self.grant)
            return
        super().receive(text)
        with self.lock:
            if self.grant is not None and self.grant.get('granted') == '1':
                try:
                    self._validate_clock(self.grant)
                    self._update_qp_lease(self.grant)
                except (ValueError, KeyError, OverflowError):
                    pass  # process() sends a classified error for this exact request

    def _dispatch_received(self, p, grant):
        if grant['granted'] != '1':
            self.grant = self.pending = None
            self._release_qp_owner_locked('reservation_denied')
            self.log('reservation_denied', **grant)
            return
        if p['operation'] != 'replace':
            # Owner promotion changes the schedule atomically. Its original
            # validation permits zero attempts and does not require a seed.
            try:
                self._validate_clock(grant)
                self._update_qp_lease(grant)
            except (ValueError, KeyError, OverflowError):
                pass
            return
        self.grant = None
        try:
            self._validate_generation_grant(p, grant)
            self._validate_clock(grant)
            if grant.get('owner_promotion', '0') != '0':
                raise ValueError('owner promotion grant on a replacement reservation')
        except (ValueError, KeyError, OverflowError) as exc:
            self._dispatch_failure(p, grant, 'generation_error', error=str(exc))
            return
        if not self._dispatch_current(p, grant):
            return
        p['generation_grant'] = grant  # Single consumption, also rejects transport duplicates.
        self._update_qp_lease(grant)
        ready, status = self._check_seed(p, grant)
        self.record_grant_processing(p, grant, operation=p['operation'],
            dispatch_stage=p['dispatch_stage'], seed_check=status['reason'], seed_ready=ready)

    def _update_qp_lease(self, grant):
        if self.qp_owner_lock is not None:
            self.qp_owner_lock['expires_wall'] = task_now(self.now) + max(0., grant_remaining(grant, self.now))

    def _dispatch_failure(self, p, grant, reason, **detail):
        self.log('grant_dispatch_rejected', request_id=p['request_id'], reason=reason,
                 previously_processed='first_grant_process_wall' in p,
                 processing_delay_wall_s=time.monotonic()-p['grant_received_wall'])
        self._finish_generation(p, grant, reason, dict(stage='grant_dispatch', **detail))

    def _dispatch_current(self, p, grant):
        if (self._expired(grant) or self._grant_age(p) >=
                float(grant['wait_budget_s'])):
            self._dispatch_failure(p, grant, 'generation_expired')
            return False
        # The publisher atomically replaces this dictionary when its target
        # changes. This early rejection is followed by full locked checks of
        # identity, region and stack before generation and again at application.
        target = self.node._trace_published_target or {}
        if target.get('observation_token') != p['event']['observation_token']:
            self._dispatch_failure(p, grant, 'context_changed')
            return False
        return True

    def _stable_seed_status(self, p, grant):
        confirmed, reason, ack = self.seed_gate.confirmed(grant)
        if not confirmed:
            return False, dict(reason=reason, commit_ack=ack)
        ready, detail = self.seed_gate.ready(self.now(), max(p['grant_received_ros_s'], ack['received']))
        detail['commit_ack'] = ack
        return ready, detail

    def _check_seed(self, p, grant):
        ready, detail = self._stable_seed_status(p, grant)
        p['dispatch_stage'] = 'awaiting_publication' if ready else 'waiting_for_seed'
        if ready and 'first_seed_ready_wall' not in p:
            now = time.monotonic()
            p['first_seed_ready_wall'] = now
            self.log('grant_first_stable_seed', request_id=p['request_id'],
                     grant_received_wall=p['grant_received_wall'],
                     processing_delay_wall_s=now-p['grant_received_wall'], **detail)
        if not ready and not p.get('seed_wait_logged'):
            p['seed_wait_logged'] = True
            self.log('generation_waiting_for_stable_seed', request_id=p['request_id'], grant=grant, **detail)
        return ready, detail

    def _dispatch_needs_publication(self):
        if not self.lock.acquire(blocking=False):
            self.tick_skip_reason = 'replacement_lock'
            return False
        try:
            p = self.pending
            if p is None:
                # A QP owner can outlive generation. Only actual deferred offers
                # need a coherent schedule here; its normal callbacks retire it.
                return bool(self.waiting_qp_trigger or self.waiting_blocker)
            if self.inflight is not None:
                return False
            self._note_reservation_processing(p)
            grant = p.get('generation_grant')
            if grant is None:
                if self.grant is not None:
                    return True  # Atomic owner promotion.
                self._expire_unanswered(p)
                return False
            if 'application' in p:
                return True  # Apply with the existing wall lease and live geometry checks.
            if not self._dispatch_current(p, grant):
                return False
            return self._check_seed(p, grant)[0]
        finally:
            self.lock.release()

    def _note_reservation_processing(self, p):
        if 'first_process_wall' not in p:
            p['first_process_wall'] = time.monotonic()
            self.log('reservation_first_processed', request_id=p['request_id'],
                     processing_delay_wall_s=p['first_process_wall']-p['offered_wall'])

    def _expire_unanswered(self, p):
        if self._offered_age(p) >= 3.:
            self.pending = None
            self._release_qp_owner_locked('reservation_timeout')
            self.log('reservation_timeout', request_id=p['request_id'])

    def _grant_age(self, pending):
        if simulation_deadlines():
            return self.now() - pending['grant_received_ros_s']
        return time.monotonic() - pending['grant_received_wall']

    @staticmethod
    def _validate_clock(grant):
        if (grant.get('lease_timing') != ('sim_v1' if simulation_deadlines() else 'wall_v2') or
                float(grant['wait_budget_s']) != 3. or
                float(grant['generation_budget_s']) != 6. or
                int(grant['deadline_ns' if simulation_deadlines() else 'deadline_wall_ns']) <= 0):
            raise ValueError('inconsistent replacement lease')

    def _expired(self, grant, compute_start=None):
        return (grant_remaining(grant, self.now) <= 0. or
                (compute_start is not None and time.monotonic()-compute_start >=
                 float(grant['generation_budget_s'])))

    def process(self):
        chain = getattr(self, 'local_chain', None)
        if chain is not None and chain.poll():
            return
        work = None
        if self.idle_tick():
            return
        if self.grant_dispatch and not self._dispatch_needs_publication():
            return
        if self.snapshot_io and self._retry_snapshot_application():
            return
        with self.owner_step() as available:
            if not available:
                return
            if self.inflight is not None:
                return
            p = self.pending
            if p is None:
                self._process_waiting_qp_trigger(); self._process_waiting_blocker()
                return
            self._note_reservation_processing(p)
            if self.grant is None and 'generation_grant' not in p:
                self._expire_unanswered(p)
                return
            grant = p.get('generation_grant', self.grant)
            if self.grant_dispatch and grant['granted'] == '1':
                if 'first_publication_lock_wall' not in p:
                    now = time.monotonic()
                    p['first_publication_lock_wall'] = now
                    self.log('grant_first_publication_lock', request_id=p['request_id'],
                             grant_received_wall=p['grant_received_wall'],
                             processing_delay_wall_s=now-p['grant_received_wall'],
                             operation=p['operation'])
            else:
                self.record_grant_processing(p, grant)
            if 'application' in p:
                # An earlier tick solved the candidate but could not take the publication locks.
                if not self.snapshot_io:
                    self._apply_generated(p, grant, *p.pop('application'))
                return
            self.grant = None
            if self.dedicated_tick or self.snapshot_io:
                p['generation_grant'] = grant
            if grant['granted'] != '1':
                self.pending = None
                self._release_qp_owner_locked('reservation_denied')
                self.log('reservation_denied', **grant)
                return
            if p['operation'] in ('promote_owner', 'restore_ancestor'):
                self._promote_owner(p, grant)
                return
            try:
                self._validate_generation_grant(p, grant)
                self._validate_clock(grant)
            except (ValueError, KeyError, OverflowError) as exc:
                self._finish_generation(p, grant, 'generation_error', dict(error=str(exc)))
                return
            if (self._expired(grant) or self._grant_age(p) >=
                    float(grant['wait_budget_s'])):
                self._finish_generation(p, grant, 'generation_expired', dict(stage='seed_wait'))
                return
            with self.node._schedule_publish_lock, self.node._obligation_lock:
                current = self._current(p)
            if not current:
                self._finish_generation(p, grant, 'context_changed', dict(stage='seed_wait'))
                return
            ready, detail = self._stable_seed_status(p, grant)
            if not ready:
                p['generation_grant'] = grant
                if not p.get('seed_wait_logged'):
                    p['seed_wait_logged'] = True
                    self.log('generation_waiting_for_stable_seed', request_id=p['request_id'],
                             grant=grant, **detail)
                return
            self.inflight = p['request_id']
            if not self.dedicated_tick or not p.get('seed_ready_logged'):
                self.log('generation_stable_seed_ready', request_id=p['request_id'], **detail)
                if self.dedicated_tick:
                    p['seed_ready_logged'] = True
            work = p, grant
        # Joint/tracker/owner callbacks and schedule publication remain runnable.
        try:
            self._generate(*work)
        finally:
            with self.lock:
                self.inflight = None
                if not self.dedicated_tick:
                    self._process_waiting_qp_trigger(); self._process_waiting_blocker()

    def _finish_generation(self, p, grant, reason, detail, new_token='none'):
        with self.lock:
            if self.snapshot_io and self.pending is not p:
                self.log('snapshot_result_discarded', request_id=p['request_id'],
                         reason='reservation_replaced')
                return
            super()._finish_generation(p, grant, reason, detail, new_token)

    def _points(self, p):
        ob = next(o for o in self.node._obligations if int(o['id']) == p['active_id'])
        return remaining_points(p['points'], p['event']['observation_token'],
            observation_region_token(ob), getattr(self.node, '_guidance_feedback', None), self.now())

    def _snapshot_current(self, p, grant):
        return (self.pending is p and p.get('generation_grant') is grant
                and p['event']['mode_epoch'] == int(grant['mode_epoch'])
                and p['event']['query_stamp_ns'] == int(grant['query_stamp_ns'])
                and p.get('target_revision') == self.target_revision and self._current(p))

    def _retry_snapshot_application(self):
        with self.lock:
            p = self.pending
            if p is None or 'application' not in p:
                return False
            if self.inflight is not None:
                return True
            self.inflight = p['request_id']
            application = p.pop('application')
            grant = p['generation_grant']
        try:
            self._apply_or_queue_snapshot(p, grant, application)
        finally:
            with self.lock:
                self.inflight = None
        return True

    def _apply_or_queue_snapshot(self, p, grant, application):
        # Publication and obligation are held throughout the final check and
        # schedule update. Grant receipt does not require either lock.
        with self.publication_access(try_only=True, include_owner=False) as available:
            if available:
                self._apply_generated(p, grant, *application)
            else:
                with self.lock:
                    if self.pending is p and p.get('generation_grant') is grant:
                        p['application'] = application

    def _generate(self, p, grant):
        n = self.node
        reason, new_token, detail = 'context_changed', 'none', {}
        finish_here = True
        started = time.monotonic()
        try:
            with self.publication_access(try_only=True) as available:
                if not available:
                    finish_here = False
                    return
                with n._schedule_publish_lock, n._obligation_lock:
                    if not self._current(p):
                        return
                    points = self._points(p)
                    measured, stamp = getattr(n, '_trace_measured', (None, float('nan')))
                    if measured is None or not 0 <= self.now()-stamp <= .2:
                        reason = 'stale_measured_state'; return
                    chain = getattr(self, 'local_chain', None)
                    if chain is not None and chain.try_start(p, grant, points):
                        # The native lease now belongs to this closed-loop sequence.
                        # The upper-level obligation and its q_vis stay in place.
                        finish_here = False
                        return
                    seed = np.asarray(measured, dtype=float).copy()
                    if self.snapshot_io:
                        with self.lock:
                            if self.pending is not p or p.get('generation_grant') is not grant:
                                return
                            excluded = sorted(self.families[p['lineage']])
                            previous_q = p['previous_q'].copy()
                        with n._lock:
                            trajectory, received, _ = n._preferred_trajectory_locked()
            if seed.shape != (7,) or not np.all(np.isfinite(seed)):
                reason = 'invalid_measured_state'; return
            if len(points) == 0:
                reason = 'observation_already_seen'; return
            if not self.snapshot_io:
                with n._lock:
                    trajectory, received, _ = n._preferred_trajectory_locked()
                with self.lock:
                    excluded = sorted(self.families[p['lineage']])
                    previous_q = p['previous_q']
            if trajectory is None:
                reason = 'no_trajectory'; return
            override = dict(excluded=excluded,
                tried_mount_groups=sorted({sensor_mount_group_id(s) for s in excluded}),
                previous_q=previous_q.tolist(), score_gap_override=.75,
                minimum_conservative_g=float(getattr(n, 'per_sensor_replacement_min_conservative_g', 0.)))
            preferred = high_witness_sensor_preference(points,
                getattr(n, 'per_sensor_high_witness_priority_enabled', False),
                getattr(n, 'per_sensor_high_witness_z_min', .85))
            if preferred:
                override.update(preferred_sensor_ids=preferred, ee_sensor_priority_first=True,
                                preference_reason='repeated_exact_vbc_high_witness')
            if not n._progressive_shared_lock.acquire(blocking=not self.dedicated_tick):
                self.tick_skip_reason = 'model_lock'
                finish_here = False
                return
            try:
                if self._expired(grant):
                    reason = 'generation_expired'; return
                n._seed_override, n._candidate_replacement_override = seed, override
                try:
                    compute_start = time.monotonic()
                    override['compute_deadline_monotonic_s'] = (compute_start+6. if simulation_deadlines() else
                        min(compute_start+6., compute_start+grant_remaining(grant, self.now)))
                    result = n._generate_active_set_waypoint(points, trajectory, .1, received)
                    compute_end = time.monotonic()
                finally:
                    n._seed_override = n._candidate_replacement_override = None
            finally:
                n._progressive_shared_lock.release()
            hybrid = (None if local_contract_enabled() and not isinstance(result, dict)
                      else result.get('per_sensor_hybrid', {}))
            detail = dict(hybrid=hybrid, points=points.tolist(), full_points=p['points'].tolist(),
                measured_seed=seed.tolist(), measured_seed_stamp=stamp,
                model_compute_wall_s=compute_end-compute_start, generation_started_wall=started,
                generation_end_ros_s=self.now(), clock_policy=grant['lease_timing'])
            # A timed-out result is neither a geometric rejection nor a tried head.
            if self._expired(grant, compute_start):
                reason = 'generation_expired'; return
            application = (result, hybrid, points, seed, override, compute_start, detail)
            if self.snapshot_io:
                detail['snapshot_target_revision'] = p['target_revision']
                finish_here = False
                self._apply_or_queue_snapshot(p, grant, application)
                return
            with self.publication_access(try_only=True) as available:
                if not available:
                    # The timer owns generation. ROS callbacks can consume neither this
                    # grant nor its solution. Revalidate on the next acquired tick.
                    with self.lock:
                        p['application'] = application
                    finish_here = False
                    return
                finish_here = False
                self._apply_generated(p, grant, *application)
        except Exception as exc:
            reason = 'generation_error'; detail['error'] = str(exc)
        finally:
            if finish_here:
                self._finish_generation(p, grant, reason, detail, new_token)

    def _apply_generated(self, p, grant, result, hybrid, points, seed, override, compute_start, detail):
        n = self.node
        reason, new_token = 'context_changed', 'none'
        try:
            if self._expired(grant, compute_start):
                reason = 'generation_expired'; return
            with (nullcontext() if self.snapshot_io else self.lock), n._schedule_publish_lock:
                with n._obligation_lock:
                    if self.snapshot_io:
                        with self.lock:
                            if not self._snapshot_current(p, grant):
                                return
                    elif not self._current(p):
                        return
                    current_points = self._points(p)
                if not len(current_points):
                    reason = 'observation_already_seen'; return
                contracted = local_contract_enabled()
                adapted = hybrid
                if contracted:
                    target, status = self._contract_target(p, grant, result, detail)
                    if target is None:
                        reason = status; return
                    adapted = publication_fields(target)
                elif hybrid.get('accepted') is not True:
                    with self.lock:
                        self.families[p['lineage']].update(int(a['sensor_id']) for a in hybrid.get('attempts', []))
                    reason = 'no_geometric_candidate'; return
                q = np.asarray(adapted['selected_q_vis'], dtype=float)
                if q.shape != (7,) or not np.all(np.isfinite(q)):
                    reason = 'invalid_candidate'; return
                live, live_stamp = getattr(n, '_trace_measured', (None, float('nan')))
                live = None if live is None else np.asarray(live, dtype=float)
                live_age = self.now()-live_stamp
                if (live is None or live.shape != (7,) or not np.all(np.isfinite(live)) or
                        not np.isfinite(live_age) or live_age < 0.):
                    reason = 'stale_measured_state'; return
                # q_vis is an absolute steering pose. Its geometry is checked
                # below without live q; native QP reconstructs and audits motion
                # from its own fresh measured state. A delayed diagnostic joint
                # callback must not discard an otherwise valid new viewpoint.
                if live_age > .2 and os.environ.get('CARE_OBSERVATION_ACTION_PROGRESS') != 'true':
                    reason = 'stale_measured_state'; return
                detail.update(application_measured_stamp=live_stamp, application_measured_q=live.tolist(),
                              application_measured_age_s=live_age,
                              application_requires_native_fresh_start=True,
                              seed_delta_inf=float(np.max(np.abs(live-seed))))
                # Recheck the proposal against the current unseen set / current
                # occupied evidence. Its path is rebuilt from live q by native QP.
                application_points = current_points
                if os.environ.get('CARE_OBSERVATION_ACTION_PROGRESS') == 'true':
                    # This absolute viewpoint was solved for this remaining
                    # subset, not for every historic point simultaneously.
                    # A stale feedback cache may expand current_points, but
                    # cannot retroactively change the proposal's objective.
                    # All other points stay in the obligation and live audits.
                    remaining_keys = {tuple(row) for row in current_points}
                    application_points = np.asarray([row for row in points
                        if tuple(row) in remaining_keys], dtype=float).reshape(-1, 3)
                    if not len(application_points):
                        reason = 'observation_already_seen'; return
                detail.update(application_points=application_points.tolist(),
                    application_full_remaining_count=len(current_points),
                    application_scope='generated_remaining_subset' if os.environ.get(
                        'CARE_OBSERVATION_ACTION_PROGRESS') == 'true' else 'fresh_full_remaining')
                if contracted:
                    geometry = local_step_geometry(n._per_sensor_runtime, application_points, target,
                                                   override['minimum_conservative_g'])
                else:
                    geometry = n._per_sensor_runtime._candidate_geometry(application_points, q,
                        int(hybrid['selected_sensor_id']), minimum_conservative_g=override['minimum_conservative_g'])
                detail['application_geometry'] = geometry
                if not geometry['accepted']:
                    reason = ('geometry_rejected:' + geometry['reject_reason']
                              if contracted else 'application_geometry_changed'); return
                if contracted:
                    self._contract_event(p, 'geometry_passed', detail)
                if self._expired(grant, compute_start):
                    reason = 'generation_expired'; return
                with self.lock:
                    poses = self.poses.setdefault(p['lineage'], [])
                    if any(np.max(np.abs(q-old)) <= .01 for old in [p['previous_q']]+poses):
                        self.families[p['lineage']].add(int(adapted['selected_sensor_id']))
                        reason = 'candidate_not_distinct'; return
                with n._obligation_lock:
                    if self.snapshot_io:
                        with self.lock:
                            if not self._snapshot_current(p, grant):
                                return
                    elif not self._current(p):
                        return
                    ob = next(o for o in n._obligations if int(o['id']) == p['active_id'])
                    ob.update(q_vis=q.copy(), q_vis_joint_mask=np.asarray(
                        adapted.get('selected_joint_mask', [1.]*7), dtype=float).reshape(7).copy(),
                        q_zero=np.asarray(result['q_zero'], dtype=float).copy(),
                        per_sensor_selected_sensor_id=int(adapted['selected_sensor_id']),
                        per_sensor_selected_sensor_frame=adapted['selected_sensor_frame'],
                        per_sensor_selected_rank=int(adapted['selected_rank']))
                    if contracted and target['kind'] == 'local_r1_direction':
                        ob['per_sensor_hybrid'] = hybrid
                    n._dependency_pins[p['active_id']] = dict(region=p['region'],
                        **observation_target_state(ob), preserve_on_growth=True)
                    n._progressive_shared_cache_key = n._progressive_shared_cache = None
                n._publish_schedule()
                new_token = n._trace_published_target['observation_token']
                with self.lock:
                    poses.append(q.copy())
                    self.families[p['lineage']].add(int(adapted['selected_sensor_id']))
                reason = 'applied_requires_existing_gates'
        except Exception as exc:
            reason = 'generation_error'; detail['error'] = str(exc)
        finally:
            self._finish_generation(p, grant, reason, detail, new_token)

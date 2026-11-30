"""ROS service, owner and audited handoff for H3. Operates only on live, native map evidence."""

from collections import OrderedDict
import hashlib
import json
import os
import struct
import threading
import time
from task_deadlines import task_now

import numpy as np
import rospy
from geometry_msgs.msg import Point
from sensor_msgs.msg import JointState, PointCloud2
from std_msgs.msg import String
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from care_collision_cdf.srv import QueryCollisionCDFPairs, QueryCollisionCDFPairsRequest
from egocentric_arm_planner.msg import CandidateTransfer
import egocentric_arm_planner

if os.getenv("CARE_CERTIFIED_SRV_ROOT"):
    egocentric_arm_planner.__path__.append(
        os.path.join(os.environ["CARE_CERTIFIED_SRV_ROOT"], "egocentric_arm_planner")
    )
from egocentric_arm_planner.srv import CertifyPath, CertifyPathResponse

from certified_path_contract import (
    canonical,
    segments,
    verify_segment,
    trajectory_digest,
)
from certified_path_search import PathSearch
from unified_margin import JOINTS

TOPIC = "/care_planner/certified_path"
VIEW = "/care_planner/viewpoint"
PLANNED = "/care_planner/local_planner/candidate_trajectory/planned"


def tokens(text):
    return dict(x.split("=", 1) for x in text.split() if "=" in x)


def registered_timing_matches(expected, candidate):
    """Compare full geometry, signed-speed knots and brake/hold timing after a fresh map binding."""
    try:
        def equal(a, b, tolerance):
            a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
            return (a.shape == b.shape and a.size and np.isfinite(a).all()
                    and np.isfinite(b).all() and np.max(abs(a - b)) <= tolerance)

        def times(segment):
            return [segment.get("advance_s",segment["prefix_s"]),segment["prefix_s"], segment["brake_end_s"], *(p[0] for p in segment["points"])]

        if (candidate["envelope_sha256"] != expected["envelope_sha256"]
            or not equal(candidate["vertices"], expected["vertices"], 1e-6)
            or not expected["segments"] or len(candidate["segments"]) != len(expected["segments"])):
            return False
        for actual, old in zip(candidate["segments"], expected["segments"]):
            if any(actual[k] != old[k] for k in ("index", "edge", "final")):
                return False
            if (not equal(times(actual), times(old), 1.01e-9)
                or not equal([p[1:] for p in actual["points"]], [p[1:] for p in old["points"]], 1e-6)):
                return False
        return True
    except (KeyError, ValueError, TypeError, IndexError):
        return False


def ros_time(ns):
    return rospy.Time(int(ns) // 10**9, int(ns) % 10**9)


def message(points, stamp):
    msg = JointTrajectory()
    msg.header.stamp, msg.joint_names = ros_time(stamp), list(JOINTS)
    for t, q, v, a in points:
        msg.points.append(
            JointTrajectoryPoint(
                positions=q,
                velocities=v,
                accelerations=a,
                time_from_start=rospy.Duration.from_sec(t),
            )
        )
    return msg


class PackedPairs(QueryCollisionCDFPairsRequest):
    """Wire-compatible ROS request for contiguous arrays of Point and float64."""

    def __init__(self, xyz, joints):
        super().__init__()
        self.xyz_bytes = np.ascontiguousarray(xyz, dtype="<f8").tobytes()
        self.joint_bytes = np.ascontiguousarray(joints, dtype="<f8").tobytes()
        self.num_pairs = len(xyz)

    def serialize(self, buff):
        buff.write(struct.pack("<I", self.num_pairs))
        buff.write(self.xyz_bytes)
        buff.write(struct.pack("<I", 7 * self.num_pairs))
        buff.write(self.joint_bytes)
        buff.write(struct.pack("<i", self.num_pairs))


class Executor:
    def __init__(self, owner):
        self.owner = owner
        self.lock = threading.RLock()
        self.solving = threading.Lock()
        self.grids = OrderedDict()
        self.offers = OrderedDict()
        self.records = OrderedDict()
        self.confirmed = set()
        self.active = None
        self.task_claim = None
        self.joints = None
        self.tracker = {}
        self.pending_wakeup = None
        self.registered_retry_profile = None
        if (os.getenv("CARE_J1_FINISH_CERTIFIED_PATH") == "true" and
                os.getenv("CARE_J1_RECOVER_CERTIFIED_PATH") == "true"):
            with open(os.environ["CARE_J1_REGISTERED_PROFILE_FILE"], "rb") as handle:
                raw_profile = handle.read()
            if hashlib.sha256(raw_profile).hexdigest() != os.environ["CARE_J1_REGISTERED_PROFILE_SHA256"]:
                raise ValueError("changed_registered_profile_for_recovery")
            self.registered_retry_profile = json.loads(raw_profile)
        self.search = PathSearch(
            os.environ["CARE_UNIFIED_COLLISION_URDF"],
            os.environ["CARE_BRAKE_START_ENVELOPE_FILE"],
            os.environ["CARE_TRACKING_ENVELOPE_FILE"],
            os.environ["CARE_PHASE_ENVELOPE_FILE"]
            if os.getenv("CARE_PHASE_ENVELOPE") == "true"
            else None,
        )
        self.max_knots = int(
            rospy.get_param(
                "/final_executable_gcdf_pair_export/gcdf_primitive_anchors/max_eval_timesteps",
                50,
            )
        )
        self.joint_limit = float(rospy.get_param("~certified_profile_joint_limit", 2.0))
        self.horizon = float(rospy.get_param("~certified_path_prefix_s", 0.25))
        self.learned_margin = float(owner.final_gcdf_safety_margin)
        self.preview = rospy.ServiceProxy(
            "/care_planner/collision_cdf/query_pairs",
            QueryCollisionCDFPairs,
            persistent=self.search.profile is not None,
        )
        self.events = rospy.Publisher(TOPIC + "/events", String, queue_size=100)
        self.request = rospy.Publisher(VIEW + "/request", String, queue_size=8)
        self.planned = rospy.Publisher(PLANNED, CandidateTransfer, queue_size=2)
        self.service = rospy.Service(
            TOPIC + "/certify_path", CertifyPath, self.service_cb
        )
        self.subs = [
            rospy.Subscriber(
                "/care_planner/confidence_map/tracking_evidence",
                PointCloud2,
                self.map_cb,
                queue_size=8,
                buff_size=2**21,
            ),
            rospy.Subscriber(
                "/care_arm/joint_states", JointState, self.joint_cb, queue_size=1
            ),
            rospy.Subscriber(
                "/care_planner/task_disposition",
                String,
                self.disposition_cb,
                queue_size=8,
            ),
            rospy.Subscriber(VIEW + "/request", String, self.offer_cb, queue_size=16),
            rospy.Subscriber(VIEW + "/event", String, self.native_cb, queue_size=16),
            rospy.Subscriber(
                "/care_planner/execution/tracker_summary",
                String,
                self.tracker_cb,
                queue_size=2,
            ),
            rospy.Subscriber(
                owner.input_topic + "/admission_status",
                String,
                self.admission_cb,
                queue_size=16,
            ),
            rospy.Subscriber(
                "/care_planner/verification_outcome",
                String,
                self.verdict_cb,
                queue_size=24,
            ),
        ]
        self.tick = rospy.Timer(rospy.Duration(0.01), self.advance)

    def emit(self, event, **fields):
        fields.update(
            event=event, ros_ns=rospy.Time.now().to_nsec(), wall_s=time.time()
        )
        if os.getenv("CARE_CERTIFIED_HANDOFF_TRACE") == "true":
            fields.update(wall_ns=time.time_ns(), monotonic_ns=time.monotonic_ns())
        data = canonical(fields)
        self.events.publish(String(data=data))
        rospy.loginfo("[CERTIFIED_PATH] %s", data)

    def archive_timed_profile(self, record, token):
        # The same recorded topic as the ownership receipts. Publish the complete
        # immutable offer once, after the initial candidate has gone to review.
        payload = dict(
            event="timed_profile",
            path_id=record["path_id"],
            token=token,
            record=record,
            ros_ns=rospy.Time.now().to_nsec(),
        )
        if os.getenv("CARE_CERTIFIED_HANDOFF_TRACE") == "true":
            payload.update(wall_ns=time.time_ns(), monotonic_ns=time.monotonic_ns())
        self.events.publish(String(data=canonical(payload)))

    def map_cb(self, m):
        try:
            state = self.search.grid.states_from_grid(m)
        except (ValueError, TypeError) as exc:
            rospy.logwarn("[CERTIFIED_PATH] invalid grid %s", exc)
            return
        stamp = m.header.stamp.to_nsec()
        with self.lock:
            prior = self.grids.get(stamp)
            if prior is not None and (
                prior[0] is None or not np.array_equal(state, prior[0])
            ):
                self.grids[stamp] = (None, None)
            else:
                self.grids[stamp] = (state, hashlib.sha256(state.tobytes()).hexdigest())
            while len(self.grids) > 96:
                self.grids.popitem(last=False)

    def joint_cb(self, m):
        try:
            ids = [m.name.index(j) for j in JOINTS]
            q = np.array([m.position[i] for i in ids])
            dq = np.array([m.velocity[i] for i in ids])
            if not np.isfinite(q).all() or not np.isfinite(dq).all():
                return
        except (ValueError, IndexError):
            return
        with self.lock:
            self.joints = (q, dq, m.header.stamp.to_nsec())

    def tracker_cb(self, m):
        with self.lock:
            self.tracker = tokens(m.data)
            s=self.active
            if (s and s.get("finish_registered") and s.get("owner") and
                    str(s["owner"])==self.tracker.get("execution_stamp_ns") and
                    self.tracker.get("execution_state") in ("STOPPING","STOPPED_HOLD")):
                self.invalidated(s,"owned_tracker_stop")

    def check_occupied(self, poses, occupied, deadline):
        """The path query uses the same final GCDF worker as the executable gate."""
        if self.search.profile:
            # Same learned worker and every occupied cell/pose pair. The service
            # and its deployed model worker accept batches of up to 8,000.
            total = len(occupied) * len(poses)
            for first in range(0, total, 8000):
                if time.monotonic() >= deadline:
                    raise TimeoutError("certification_deadline")
                ids = np.arange(first, min(total, first + 8000))
                req = PackedPairs(
                    occupied[ids % len(occupied)], poses[ids // len(occupied)]
                )
                response = self.preview(req)
                distances = np.asarray(response.distance)
                if (
                    not response.success
                    or len(distances) != len(ids)
                    or not np.isfinite(distances).all()
                ):
                    return dict(reason="occupied_gcdf_unavailable")
                if distances.min() < self.learned_margin:
                    return dict(
                        reason="occupied_gcdf", minimum_m=float(distances.min())
                    )
            return None
        for group in np.array_split(
            occupied, max(1, int(np.ceil(len(poses) * len(occupied) / 2048)))
        ):
            if not len(group):
                continue
            if time.monotonic() >= deadline:
                raise TimeoutError("certification_deadline")
            cloud = np.tile(group, (len(poses), 1))
            qs = np.repeat(poses, len(group), axis=0)
            response = self.preview(
                [Point(*p) for p in cloud], qs.ravel().tolist(), len(qs)
            )
            dist = np.asarray(response.distance)
            if (
                not response.success
                or len(dist) != len(qs)
                or not np.isfinite(dist).all()
            ):
                return dict(reason="occupied_gcdf_unavailable")
            if np.min(dist) < self.learned_margin:
                return dict(reason="occupied_gcdf", minimum_m=float(np.min(dist)))
        return None

    def certify(self, q, goals, stamp):
        start = time.monotonic()
        deadline = start + 1.0
        with self.lock:
            state, identity = self.grids.get(stamp, (None, None))
        if state is None:
            return None, dict(
                reason="snapshot_unavailable", elapsed_wall_s=time.monotonic() - start
            )
        if not self.solving.acquire(blocking=False):
            return None, dict(
                reason="certifier_busy", elapsed_wall_s=time.monotonic() - start
            )
        result = []
        done = threading.Event()

        def work():
            try:
                result.extend(
                    self.search.run(
                        q,
                        goals,
                        stamp,
                        state,
                        self.check_occupied,
                        deadline,
                        horizon=self.horizon,
                        joint_limit=self.joint_limit,
                        max_knots=self.max_knots,
                    )
                )
            except Exception as exc:
                result.extend([None, dict(reason=str(exc) or type(exc).__name__)])
            finally:
                self.solving.release()
                done.set()

        threading.Thread(target=work, daemon=True).start()
        if not done.wait(max(0.0, deadline - time.monotonic())):
            record, detail = None, dict(reason="certification_deadline")
        else:
            record, detail = result
            if time.monotonic() > deadline:
                record, detail = None, dict(reason="certification_deadline")
        detail.update(
            elapsed_wall_s=time.monotonic() - start, map_ns=stamp, map_sha256=identity
        )
        if record:
            with self.lock:
                self.records[record["path_id"]] = record
                while len(self.records) > 24:
                    self.records.popitem(last=False)
        return record, detail

    def service_cb(self, req):
        stamp = req.map_snapshot_stamp.to_nsec()
        res = CertifyPathResponse(map_snapshot_stamp=req.map_snapshot_stamp)
        if not len(req.goal_set) or len(req.goal_set) % 7:
            res.reason = "invalid_goal_set"
            return res
        rec, info = self.certify(
            req.q_start, np.asarray(req.goal_set).reshape(-1, 7), stamp
        )
        res.certified = rec is not None
        res.reason = canonical(info)
        res.elapsed_wall_s = info["elapsed_wall_s"]
        res.map_sha256 = info.get("map_sha256", "")
        if rec:
            res.path_id = rec["path_id"]
            res.path.joint_names = list(JOINTS)
            res.path.header.stamp = ros_time(stamp)
            if "segments" in rec:
                from certified_speed_profile import execution_points

                res.path = message(execution_points(rec["segments"]), stamp)
            else:
                res.path.points = [
                    JointTrajectoryPoint(positions=row) for row in rec["vertices"]
                ]
        self.emit("service_result", path_id=res.path_id, **info)
        return res

    def disposition_cb(self, m):
        f = tokens(m.data)
        if (
            f.get("source") != "local_sparse_scp_planner"
            or f.get("state") != "replan_exhausted"
            or f.get("authenticated_path_requested") != "1"
        ):
            return
        with self.lock:
            if self.active or not self.grids or self.joints is None:
                return
            claim = (f.get("goal"), f.get("epoch"), f.get("cycle"))
            if self.task_claim == claim:
                return
            stamp = next(reversed(self.grids))
            _, state_hash = self.grids[stamp]
            for path, rec in reversed(self.records.items()):
                if (
                    rec["map_sha256"] != state_hash
                    or np.max(abs(np.asarray(rec["vertices"][0]) - self.joints[0]))
                    > 1e-3
                ):
                    continue
                # Native planner separately checks the terminal FK, real goal revision,
                # recovery epoch and exhaustion state before acknowledging this operation.
                self.task_claim = claim
                request = dict(
                    action="certified_task_offer",
                    id=rospy.Time.now().to_nsec(),
                    token="care_path_v1_" + path,
                    path_id=path,
                    q=rec["vertices"][-1],
                    goal=int(f["goal"]),
                    epoch=int(f["epoch"]),
                    frontier_stamp_ns=stamp,
                )
                self.request.publish(String(data=canonical(request)))
                break

    def offer_cb(self, m):
        try:
            data = json.loads(m.data)
        except ValueError:
            return
        if data.get("action") not in ("offer", "certified_task_offer"):
            return
        with self.lock:
            self.offers[data["token"]] = data
            while len(self.offers) > 12:
                self.offers.popitem(last=False)
            self.try_begin(data["token"])

    def native_cb(self, m):
        f = tokens(m.data)
        token = f.get("observation_token")
        if not token:
            return
        with self.lock:
            if f.get("event") == "started":
                self.confirmed.add(token)
                self.try_begin(token)
            elif f.get("event") not in ("request_normal", "at_view"):
                self.confirmed.discard(token)
                self.offers.pop(token, None)
                if self.active and self.active["token"] == token:
                    self.emit(
                        "released",
                        token=token,
                        path_id=self.active.get("path_id"),
                        reason=f["event"],
                    )
                    self.active = None

    def try_begin(self, token):
        if token not in self.confirmed or token not in self.offers or self.active:
            return
        data = self.offers[token]
        finish_registered=(os.getenv("CARE_J1_FINISH_CERTIFIED_PATH")=="true" and
                data.get("finish_registered_path") is True and data.get("action")=="offer" and
                data.get("experiment")=="target_sequence" and self.search.profile)
        self.active = dict(
            token=token,
            id=data["id"],
            q=data["q"],
            speed=float(data.get("certified_joint_speed", 0.1)),
            map_ns=int(data["frontier_stamp_ns"]),
            step=0,
            retries=0,
            finish_registered=bool(finish_registered),
            recover_registered=bool(finish_registered and self.registered_retry_profile is not None),
            phase="waiting_for_certification",
            since=task_now(),
            last_raw=0,
        )
        self.emit("waiting_for_certification", token=token, id=data["id"])

    def finish(self, session, reason):
        if self.active is not session:
            return
        self.emit(
            "returned_to_normal",
            token=session["token"],
            path_id=session.get("path_id"),
            reason=reason,
        )
        self.request.publish(
            String(
                data=canonical(
                    dict(
                        action="end",
                        token=session["token"],
                        id=session["id"],
                        reason=reason,
                    )
                )
            )
        )
        self.confirmed.discard(session["token"])
        self.offers.pop(session["token"], None)
        self.active = None

    def submit(self, s):
        part = s["parts"][s["step"]]
        stamp = max(rospy.Time.now().to_nsec(), s["last_raw"] + 1)
        desc = dict(
            kind="care_certified_path_v1",
            token=s["token"],
            path_token="care_path_v1_" + s["path_id"],
            path_id=s["path_id"],
            segment=s["step"],
            edge=part["edge"],
            prefix_s=part["prefix_s"],
            brake_end_s=part["brake_end_s"],
            predecessor_ns=s.get("owner", 0),
            handoff_ns=s.get("handoff", 0),
            raw_ns=stamp,
        )
        traj = message(part["points"], stamp)
        desc["curve_sha256"] = trajectory_digest(traj)
        if "advance_s" in part:
            desc["advance_s"] = part["advance_s"]
        err = verify_segment(s["record"], desc, traj)
        s.update(
            last_raw=stamp,
            desc=desc,
            phase="waiting_for_review",
            since=task_now(),
        )
        self.planned.publish(
            CandidateTransfer(
                action="planned",
                trajectory=traj,
                planned_prefix_context=canonical(desc),
            )
        )
        self.emit("submitted", **desc, path_error_rad=err)

    def invalidated(self, s, reason):
        if self.active is not s:
            return
        self.emit(
            "audit_or_lease_failed",
            token=s["token"],
            path_id=s.get("path_id"),
            reason=reason,
        )
        if s["retries"] or (s.get("finish_registered") and not s.get("recover_registered")):
            self.finish(s, "certified_path_invalidated")
        else:
            s.update(
                retries=1,
                phase="wait_certified_hold",
                since=task_now(),
                desc=None,
                prepared_ns=0,
            )

    def admission_cb(self, m):
        f = tokens(m.data)
        if f.get("admission_stage") not in ("cancelled", "rejected", "expired"):
            return
        with self.lock:
            s = self.active
            if (
                s
                and s["phase"] == "waiting_for_review"
                and str(s["last_raw"])
                in (f.get("raw_stamp_ns"), f.get("raw_candidate_stamp_ns"))
            ):
                self.invalidated(s, f.get("reason", f["admission_stage"]))

    def verdict_cb(self, m):
        f = tokens(m.data)
        with self.lock:
            s = self.active
            if not s or str(s["last_raw"]) != f.get("raw_candidate_stamp_ns"):
                return
            if s["phase"] != "waiting_for_review":
                return
            if f.get("committed") != "1":
                self.invalidated(
                    s, f.get("failure_kind") or f.get("safety_gate", "review_refused")
                )
                return
            owner = int(f["execution_stamp_ns"])
            part = s["parts"][s["step"]]
            self.emit(
                "committed",
                token=s["token"],
                path_id=s["path_id"],
                segment=s["step"],
                execution_ns=owner,
                signed_ns=s.get("prepared_ns") or owner,
                raw_ns=s["last_raw"],
                curve_sha256=s["desc"]["curve_sha256"],
            )
            s.update(
                owner=owner,
                handoff=owner + round(part.get("advance_s",part["prefix_s"]) * 1e9),
                hold_after=owner + round(part["brake_end_s"] * 1e9),
                step=s["step"] + 1,
                prepared_ns=0,
                phase="running_final" if part["final"] else "segment_ready",
                since=task_now(),
            )
            if s["phase"] == "segment_ready" and os.getenv("CARE_CERTIFIED_HANDOFF_PIPELINE") == "true":
                self.submit(s)

    def advance(self, _):
        with self.lock:
            s = self.active
            if not s:
                return
            now = rospy.Time.now().to_nsec()
            if s["phase"] == "running_final":
                if (
                    self.joints
                    and 0 <= now - self.joints[2] <= 50000000
                    and np.max(abs(self.joints[1])) <= 0.01
                    and np.max(abs(self.joints[0] - s["q"])) <= 0.02
                ):
                    self.finish(s, "certified_path_complete")
                return
            if s["phase"] == "segment_ready":
                self.submit(s)
                return
            if (
                s["phase"] == "waiting_for_review"
                and task_now() - s["since"] > 1.5
            ):
                self.invalidated(s, "review_deadline")
            if s["phase"] not in ("wait_certified_hold", "waiting_for_certification"):
                return
            if (
                self.joints is None
                or not 0 <= now - self.joints[2] <= 50000000
                or np.max(abs(self.joints[1])) > 0.01
            ):
                return
            if s["phase"] == "wait_certified_hold":
                if s.get("owner") and now < s.get("hold_after", s.get("handoff", 0)):
                    return
                if (
                    self.tracker.get("execution_state")
                    not in ("HOLD", "HOLDING", "IDLE")
                    and self.tracker.get("complete") != "1"
                ):
                    return
                if not self.grids:
                    return
                s["map_ns"] = next(reversed(self.grids))
            s["phase"] = "certifying"
            q = self.joints[0].copy()
            stamp = s["map_ns"]
            goal = list(s["q"])
        rec, info = self.certify(q, [goal], stamp)
        with self.lock:
            self.emit(
                "certification",
                token=s["token"],
                id=s["id"],
                q_start=q.tolist(),
                q_goal=goal,
                path_id=rec and rec["path_id"],
                **info,
            )
            if self.active is not s:
                return
            if not rec:
                self.finish(s, "certified_path_invalidated")
                return
            if (os.getenv("CARE_CERTIFIED_HANDOFF_PIPELINE") == "true" and s.get("finish_registered")
                    and not s.get("owner") and not s["retries"]):
                from certified_handoff_groups import matches_registered_motion
                if self.registered_retry_profile is None or not matches_registered_motion(self.registered_retry_profile, rec):
                    self.emit("registered_initial_refused", token=s["token"], path_id=rec["path_id"],
                              reason="first_motion_must_follow_registered_profile")
                    self.finish(s, "certified_path_invalidated")
                    return
            if s.get("recover_registered") and s["retries"]:
                if os.getenv("CARE_CERTIFIED_HANDOFF_PIPELINE") == "true":
                    from certified_handoff_groups import matches_registered_motion
                    matches = matches_registered_motion(self.registered_retry_profile, rec)
                else:
                    matches = registered_timing_matches(self.registered_retry_profile, rec)
                prior_owner = s.get("owner", 0)
                self.emit("registered_retry_profile", token=s["token"], path_id=rec["path_id"],
                          prior_path_id=s.get("path_id"), prior_execution_ns=prior_owner,
                          matches_registered=matches)
                if not prior_owner and not matches:
                    self.emit("registered_retry_refused", token=s["token"], path_id=rec["path_id"],
                              reason="first_motion_must_follow_registered_profile")
                    self.finish(s, "certified_path_invalidated")
                    return
            try:
                pieces = (
                    rec["segments"]
                    if "segments" in rec
                    else segments(
                        rec["vertices"],
                        self.search.table,
                        horizon=self.horizon,
                        joint_speed=s["speed"],
                    )
                )
            except ValueError as exc:
                self.emit("parameterization_failed", token=s["token"], reason=str(exc))
                self.finish(s, "certified_path_invalidated")
                return
            s.update(
                path_id=rec["path_id"],
                record=rec,
                parts=pieces,
                step=0,
                owner=0,
                handoff=0,
                prepared_ns=0,
            )
            self.emit(
                "path_bound",
                token=s["token"],
                id=s["id"],
                record={k: v for k, v in rec.items() if k != "segments"},
                segments=len(pieces),
            )
            self.submit(s)
            if "segments" in rec:
                threading.Thread(
                    target=self.archive_timed_profile,
                    args=(rec, s["token"]),
                    daemon=True,
                ).start()

    def owns_other_candidate(self, desc):
        with self.lock:
            return self.active is not None and not self.offer_valid(
                desc or {}, (desc or {}).get("raw_ns", -1)
            )

    def offer_valid(self, desc, raw_ns):
        with self.lock:
            s = self.active
            return bool(
                s
                and s.get("desc") == desc
                and desc.get("raw_ns") == raw_ns
                and s["phase"] == "waiting_for_review"
            )

    def geometry_error(self, desc, traj):
        with self.lock:
            if not self.offer_valid(desc, desc["raw_ns"]):
                raise ValueError("certified_path_owner_changed")
            return verify_segment(self.active["record"], desc, traj)

    def no_new_hazards(self, audit_map_ns):
        with self.lock:
            if not self.grids or audit_map_ns not in self.grids:
                return False
            old, _ = self.grids[audit_map_ns]
            latest, _ = self.grids[next(reversed(self.grids))]
            return (
                old is not None
                and latest is not None
                and not np.any((old != latest) & (latest != 1))
            )

    def handoff(self, desc, traj, now, fields_ok, callback):
        """Stage a signed successor before braking. Re-enter the ordinary final checks at activation."""
        with self.lock:
            if not self.offer_valid(desc, desc["raw_ns"]):
                return "certified_path_owner_changed"
            self.geometry_error(desc, traj)
            if not fields_ok:
                return "certified_path_preflight_failed"
            s = self.active
            ns = now.to_nsec()
            if not desc["predecessor_ns"]:
                return ""
            if self.owner._last_execution_stamp_ns != desc["predecessor_ns"]:
                return "certified_path_predecessor_changed"
            at = desc["handoff_ns"]
            if ns < at and not s.get("prepared_ns"):
                s["prepared_ns"] = ns
                self.emit(
                    "signed_before_brake",
                    token=s["token"],
                    path_id=s["path_id"],
                    segment=s["step"],
                    signed_ns=ns,
                    handoff_ns=at,
                )
                # No waits under the continuity mutex. Fresh G2, wrist, map, owner and
                # measured-start checks run again before the signed geometry is issued.
                self.pending_wakeup = rospy.Timer(
                    rospy.Duration.from_sec((at - ns) / 1e9),
                    lambda _: callback(),
                    oneshot=True,
                )
            if not s.get("prepared_ns") or ns > at + 5000000:
                return "certified_path_handoff_missed"
            return "waiting" if ns < at else ""

"""Bounded local observation steering under a native, signed replacement lease."""

from collections import Counter
from itertools import product
import os
import threading
import time
from task_deadlines import task_now

import numpy as np

from local_chain_rays import CELL, RAY_COUNTS, RawRayJoin, cell_center, cell_key

STEP = 0.05
GAIN = 0.005
PROPOSAL_LIMIT = STEP - 0.001
NEAR = -0.020
CORNERS = np.array(list(product((-0.5, 0.5), repeat=3))) * CELL


def env_cell(value):
    if value is None or value == "":
        return None
    try:
        cell = tuple(int(v) for v in value.split(","))
        if len(cell) != 3 or min(cell) < 0:
            raise ValueError
    except ValueError:
        raise ValueError(
            "CARE_LOCAL_OBSERVATION_CHAIN_CELL must be three nonnegative integer indices"
        )
    return cell


def wire_values(text):
    words = [w.split("=", 1) for w in text.split() if "=" in w]
    result = dict(words)
    return result if len(result) == len(words) else {}


def encode(values):
    def fmt(v):
        if isinstance(v, (tuple, list, np.ndarray)):
            return ",".join(format(float(x), ".17g") for x in v)
        if isinstance(v, float):
            return format(v, ".17g")
        return str(v)

    return " ".join(k + "=" + fmt(v) for k, v in values.items())


def choose_cell(points, original, requested):
    known = {cell_key(p) for p in original if np.isfinite(p).all()}
    active = [
        cell_key(p) for p in points if np.isfinite(p).all() and cell_key(p) in known
    ]
    if requested is None:
        return active[0] if active else None
    return requested if requested in active else None


def finite_q(q):
    q = np.asarray(q, dtype=float)
    return q if q.shape == (7,) and np.isfinite(q).all() else None


def select_step(runtime, seed, points, candidates, minimum_g, direction_origin=None):
    """Original .05-rad local directions; conservative G covers the entire closed cell."""
    point = np.asarray(points, float).reshape(3)
    corners = point + CORNERS
    choices = []
    diagnostics = []
    for row in candidates:
        sid = row.get("sensor_id")
        q = finite_q(row.get("q"))
        if (
            isinstance(sid, bool)
            or not isinstance(sid, (int, np.integer))
            or not 0 <= sid < 8
            or q is None
        ):
            diagnostics.append(dict(reason="invalid_r1_direction"))
            continue
        delta = q - (seed if direction_origin is None else direction_origin)
        if np.max(np.abs(delta)) > STEP + 1e-6:
            diagnostics.append(
                dict(sensor=int(sid), reason="step_exceeds_original_bound")
            )
            continue
        mask = runtime.sensor_masks[sid].detach().cpu().numpy().astype(float)
        if mask.shape != (7,) or not np.isin(mask, [0, 1]).all() or not np.any(mask):
            diagnostics.append(dict(sensor=int(sid), reason="invalid_r1_joint_mask"))
            continue
        # Float32 round-off in the existing .05-rad proposal never expands the bound.
        displacement = np.clip(delta, -STEP, STEP) * mask
        max_delta = np.max(np.abs(displacement))
        # Leave room for measured motion between optical evaluation and native
        # admission. The native check still uses the actual start and 0.05 rad.
        if max_delta > PROPOSAL_LIMIT:
            displacement *= PROPOSAL_LIMIT / max_delta
        q = seed + displacement
        if (
            np.max(np.abs(q - seed)) <= 1e-6
            or np.any(q < runtime.q_min_np)
            or np.any(q > runtime.q_max_np)
        ):
            diagnostics.append(dict(sensor=int(sid), reason="invalid_bounded_step"))
            continue
        first = float(runtime._fov_objective(corners, seed, sid))
        end = float(runtime._fov_objective(corners, q, sid))
        d = dict(
            sensor=int(sid),
            q=q.tolist(),
            mask=mask.tolist(),
            start_margin_m=first,
            target_margin_m=end,
            predicted_gain_m=end - first,
            fov_checked=0,
            full_fov_result=None,
        )
        if not np.isfinite([first, end]).all():
            d["reason"] = "nonfinite_margin"
            diagnostics.append(d)
            continue
        if end - first < GAIN and end < NEAR:
            d["reason"] = "insufficient_margin_gain"
            diagnostics.append(d)
            continue
        # A far-field steering move may improve sight of a currently occluded
        # cell. The optical LOS result stays attached to it as evidence. At
        # the near boundary the original complete acceptance is compulsory.
        full = runtime._candidate_geometry(
            point[None, :], q, int(sid), minimum_conservative_g=minimum_g
        )
        d.update(
            full_fov_result=full["reject_reason"],
            primitive_self_occluded=bool(full.get("any_primitive_self_occluded")),
            external_occlusion=full.get("external_occlusion"),
        )
        if end >= NEAR:
            d["fov_checked"] = int(
                full.get("accepted") is True
                and not d["primitive_self_occluded"]
                and not (d["external_occlusion"] or {}).get("blocked", False)
            )
            if not d["fov_checked"]:
                d["reason"] = "full_fov_rejected"
                diagnostics.append(d)
                continue
        d["reason"] = "full_fov" if d["fov_checked"] else "relative_gain"
        diagnostics.append(d)
        choices.append(d)
    return (
        max(
            choices,
            key=lambda d: (d["target_margin_m"], d["predicted_gain_m"], -d["sensor"]),
        )
        if choices
        else None
    ), diagnostics


class LocalObservationChain:
    def __init__(self, runtime, requested):
        self.runtime = runtime
        self.node = runtime.node
        self.requested = requested
        self.lock = threading.RLock()
        self.active = None
        self.retired = set()
        self.published = None
        self.now = lambda: round(runtime.now() * 1e9)
        self.raw = RawRayJoin(self)

    def log(self, event, **data):
        self.runtime.log("local_chain_" + event, **data)

    def publication(self, ob, target):
        token = target.get("observation_token")
        cells = tuple(sorted({cell_key(p) for p in ob["points"]}))
        observed = (token, target.get("region_token"), int(ob["id"]), cells)
        with self.lock:
            if self.published == observed:
                return
            self.published = observed
            if (
                self.active is not None
                and self.active["identity"]["observation_token"] != token
            ):
                self.active.setdefault("token_invalidated_ros_ns", self.now())
        self.log(
            "live_blocker_region",
            observation_token=token,
            region_token=observed[1],
            obligation_id=observed[2],
            cells=cells,
            requested_cell=self.requested,
            requested_cell_present=self.requested in cells
            if self.requested is not None
            else None,
        )

    def owns(self, token):
        with self.lock:
            return (
                self.active is not None
                and self.active["identity"]["observation_token"] == token
            )

    def try_start(self, p, grant, points):
        cell = choose_cell(points, p["points"], self.requested)
        if cell is None:
            self.log(
                "target_outside_live_obligation",
                request_id=p["request_id"],
                requested_cell=self.requested,
                observation_token=p["event"]["observation_token"],
                original_points=p["points"].tolist(),
            )
            return False
        key = dict(
            request_id=int(p["request_id"]),
            mode_epoch=int(grant["mode_epoch"]),
            query_stamp_ns=int(grant["query_stamp_ns"]),
            observation_token=p["event"]["observation_token"],
            obligation_id=int(p["active_id"]),
            cell=cell,
        )
        if not key["observation_token"].startswith("care_obs_v1_"):
            return False
        lineage = (
            key["mode_epoch"],
            key["observation_token"],
            key["obligation_id"],
            cell,
        )
        s = dict(
            identity=key,
            lineage=lineage,
            p=p,
            grant=grant,
            step=1,
            state="generating",
            since_ns=self.now(),
            sensor=-1,
            fixed_head=None,
            seen=set(),
            weak=0,
            counts=Counter(),
            total=Counter(),
            committed=None,
            generation_started_wall=task_now(self.runtime.now),
            issued_ns=0,
        )
        s["step_started"] = {1: s["since_ns"]}
        s["per_step_counts"] = {1: s["counts"]}
        with self.lock:
            if self.active is not None:
                return False
            self.active = s
            retired = lineage in self.retired
        self.log(
            "opened",
            **key,
            step=1,
            step_started_ros_ns=s["since_ns"],
            region_token=(self.node._trace_published_target or {}).get("region_token"),
            real_blocker_points=np.asarray(points).tolist(),
        )
        if retired:
            self.stop(
                s, "no_progress", detail="previously_terminated_same_token_and_cell"
            )
        return True

    def current(self, s):
        target = self.node._trace_published_target or {}
        return target.get("observation_token") == s["identity"]["observation_token"]

    def transmit(self, s, action, **fields):
        required = {
            "chain_step": "await_accept",
            "chain_feedback": "await_ready",
            "chain_echo": "await_stop",
            "chain_stop": "await_stop",
        }
        # Serialize the final publication with terminal callbacks. The ROS
        # publisher queues one small String; all model/geometry work is outside.
        with self.lock:
            if self.active is not s or s["state"] != required[action]:
                return
            msg = dict(action=action, **s["identity"], step=s["step"], **fields)
            self.runtime.send(encode(msg))
        self.log("sent_" + action, **{k: v for k, v in msg.items() if k != "action"})

    def stop(self, s, reason, **fields):
        with self.lock:
            if self.active is not s or s["state"] == "await_stop":
                return
            s["state"] = "await_stop"
            s["stop_started"] = task_now(self.runtime.now)
            s["stop_reason"] = reason
            s["activity_ended_ros_ns"] = self.now()
            if reason == "token_invalid":
                s.setdefault("token_invalidated_ros_ns", s["activity_ended_ros_ns"])
        self.transmit(s, "chain_stop", reason=reason)
        self.log(
            "stop_requested", **s["identity"], step=s["step"], reason=reason, **fields
        )

    def finish(self, s, reason):
        with self.lock:
            if self.active is not s:
                return
            self.active = None
            ended = s.setdefault("activity_ended_ros_ns", self.now())
            self.retired.add(s["lineage"])
            detail = {k: s["total"][k] for k in (*RAY_COUNTS, "verified_head_frames")}
            last_step = dict(
                issued_ns=s.get("issued_ns") or None,
                signed=s["committed"],
                completed_stamp_ns=s.get("completed_ns"),
                start_margin_m=s.get("start_margin"),
                proposed_end_margin_m=s.get("proposed_end_margin"),
                measured_end_margin_m=s.get("measured_end_margin"),
                sensor=s["sensor"],
                counts={
                    k: s["counts"][k] for k in (*RAY_COUNTS, "verified_head_frames")
                },
            )
        with self.runtime.lock:
            if self.runtime.pending is s["p"]:
                self.runtime.pending = None
                self.runtime.grant = None
                self.runtime._release_qp_owner_locked(reason)
        self.log(
            "finished",
            **s["identity"],
            step=s["step"],
            reason=reason,
            counts=detail,
            last_step=last_step,
            step_started_ros_ns=s["step_started"][s["step"]],
            activity_ended_ros_ns=ended,
            token_invalidated_ros_ns=s.get("token_invalidated_ros_ns"),
        )

    def event(self, text):
        d = wire_values(text)
        if d.get("action") != "chain_event":
            return False
        invalid_ready = None
        with self.lock:
            s = self.active
            if s is None:
                return True
            expected = wire_values(encode(dict(**s["identity"], step=s["step"])))
            if any(d.get(k) != v for k, v in expected.items()):
                self.log("unmatched_native_event", expected=expected, received=d)
                return True
            state = d.get("state")
            if state in ("rejected", "stopped"):
                end = d.get("reason", state)
            else:
                end = None
                if s["state"] == "await_stop":
                    return True
                if state == "accepted" and s["state"] == "await_accept":
                    s["state"] = "await_commit"
                elif state == "committed" and s["state"] in (
                    "await_accept",
                    "await_commit",
                ):
                    try:
                        stamps = {
                            k: int(d[k])
                            for k in (
                                "raw_candidate_stamp_ns",
                                "audited_trajectory_stamp_ns",
                                "execution_stamp_ns",
                            )
                        }
                        if min(stamps.values()) <= 0:
                            raise ValueError
                    except (KeyError, ValueError):
                        self.log("invalid_native_commit", received=d)
                        return True
                    s["committed"] = stamps
                    s["state"] = "await_completed"
                elif state == "completed" and s["state"] == "await_completed":
                    try:
                        complete = int(d["completed_stamp_ns"])
                        if complete < int(s["committed"]["execution_stamp_ns"]) or any(
                            int(d[k]) != v for k, v in s["committed"].items()
                        ):
                            return True
                    except (KeyError, ValueError):
                        return True
                    s["completed_ns"] = complete
                    s["state"] = "measuring"
                    s["measurement_started"] = task_now(self.runtime.now)
                elif (
                    state == "ready"
                    and s["state"] == "await_ready"
                    and (s["step"] >= 6 or s["weak"] >= 2)
                ):
                    invalid_ready = "step_limit" if s["step"] >= 6 else "no_progress"
                elif state == "ready" and s["state"] == "await_ready" and s["step"] < 6:
                    s.update(
                        step=s["step"] + 1,
                        completed_ns=None,
                        measured_end_margin=None,
                        start_margin=None,
                        proposed_end_margin=None,
                        state="generating",
                        sensor=s["fixed_head"],
                        counts=Counter(),
                        committed=None,
                        generation_started_wall=task_now(self.runtime.now),
                        issued_ns=0,
                    )
                    s["step_started"][s["step"]] = self.now()
                    s["per_step_counts"][s["step"]] = s["counts"]
                else:
                    return True
        self.log(
            "native_" + str(state),
            native=d,
            **s["identity"],
            active_step=s["step"],
            step_started_ros_ns=s["step_started"][s["step"]],
            token_invalidated_ros_ns=s.get("token_invalidated_ros_ns"),
        )
        if end is not None:
            self.finish(s, end)
        elif invalid_ready is not None:
            self.stop(s, invalid_ready, detail="ready_after_terminal_measurement")
        return True

    def ray_interest(self):
        with self.lock:
            s = self.active
            if s is None or s["state"] == "await_stop" or not self.current(s):
                return None
            return (
                s["since_ns"],
                s["sensor"],
                s["identity"]["cell"],
                (s["identity"]["request_id"], s["step"]),
            )

    def source_problem(self, reason):
        with self.lock:
            s = self.active
        if s is not None:
            self.stop(s, "source_evidence_unavailable", detail=reason)

    def measured_rays(self, owner, sid, source_ns, packet, counts, witness=None):
        with self.lock:
            s = self.active
            if (
                not s
                or owner[0] != s["identity"]["request_id"]
                or not self.current(s)
                or s["state"] == "await_stop"
            ):
                return
            frame = (sid, source_ns)
            if (
                frame in s["seen"]
                or not s["since_ns"] <= source_ns <= packet[0] <= self.now()
            ):
                return
            s["seen"].add(frame)
            counts = dict(counts, verified_head_frames=1)
            actual_step = max(
                i for i, begin in s["step_started"].items() if begin <= source_ns
            )
            bucket = s["per_step_counts"][actual_step]
            bucket.update(counts)
            s["total"].update(counts)
            if not counts["source_hits"]:
                return
            s["last_endpoint_packet_ns"] = packet[0]
            s["state"] = "await_stop"
            s["stop_started"] = task_now(self.runtime.now)
            s["stop_reason"] = "blocked_region_echo"
            s["activity_ended_ros_ns"] = self.now()
            payload = {k: bucket[k] for k in RAY_COUNTS}
        self.log(
            "raw_endpoint_hit",
            **s["identity"],
            step=s["step"],
            head=sid,
            selected_head=s["sensor"],
            source_stamp_ns=source_ns,
            fused_stamp_ns=packet[0],
            original_payload_sha256=packet[1],
            frame_counts=counts,
            source_step=actual_step,
            raw_witness=witness,
        )
        self.transmit(
            s,
            "chain_echo",
            packet_stamp_ns=packet[0],
            source_stamp_ns=source_ns,
            hit_sensor_id=sid,
            echo_source_step=actual_step,
            **payload,
        )

    def measured(self, after=0):
        pair = getattr(self.node, "_trace_measured", (None, float("nan")))
        q = finite_q(pair[0])
        stamp = float(pair[1])
        if q is None or not np.isfinite(stamp):
            return None
        t = round(stamp * 1e9)
        return (
            (q.copy(), t) if t >= after and 0 <= self.now() - t <= 200_000_000 else None
        )

    def generate(self, s):
        n = self.node
        start = self.measured()
        if start is None:
            return
        if not n._progressive_shared_lock.acquire(blocking=False):
            return
        try:
            import torch

            seed, stamp = start
            center = cell_center(s["identity"]["cell"])
            pts = torch.as_tensor(
                center.reshape(1, 3), device=n.device, dtype=torch.float32
            )
            tensor = torch.as_tensor(
                seed.reshape(1, 7), device=n.device, dtype=torch.float32
            )
            excluded = (
                ()
                if s["fixed_head"] is None
                else tuple(j for j in range(8) if j != s["fixed_head"])
            )
            result = n._local_r1_view(pts, tensor, excluded)
            rows = (result or {}).get("per_sensor_hybrid", {}).get("candidates", [])
            if s["fixed_head"] is not None:
                rows = [r for r in rows if r.get("sensor_id") == s["fixed_head"]]
            latest = self.measured()
            if latest is None:
                return
            live, stamp = latest
            candidate, diagnostics = select_step(
                n._per_sensor_runtime,
                live,
                center,
                rows,
                float(getattr(n, "per_sensor_replacement_min_conservative_g", 0.0)),
                direction_origin=np.asarray(
                    (result or {}).get("q_zero", seed), dtype=float
                ),
            )
        finally:
            n._progressive_shared_lock.release()
        with self.lock:
            if self.active is not s or s["state"] != "generating":
                return
            if not self.current(s):
                return
            if candidate is not None:
                s.update(
                    state="await_accept",
                    sensor=candidate["sensor"],
                    fixed_head=candidate["sensor"],
                    seed_q=live.copy(),
                    seed_stamp=stamp,
                    start_margin=candidate["start_margin_m"],
                    proposed_end_margin=candidate["target_margin_m"],
                    issued_ns=self.now(),
                    stage_wall=task_now(self.runtime.now),
                )
        if candidate is None:
            self.log(
                "target_present_no_candidate",
                **s["identity"],
                step=s["step"],
                measured_seed=live.tolist(),
                candidate_evidence=diagnostics,
            )
            self.stop(s, "geometry_rejected" if rows else "no_progress")
            return
        self.log(
            "proposal",
            **s["identity"],
            step=s["step"],
            selected=candidate,
            candidates=diagnostics,
        )
        self.transmit(
            s,
            "chain_step",
            sensor_id=candidate["sensor"],
            q_target=candidate["q"],
            mask=candidate["mask"],
            seed_q=live.tolist(),
            seed_stamp_ns=stamp,
            start_margin_m=candidate["start_margin_m"],
            target_margin_m=candidate["target_margin_m"],
            fov_checked=candidate["fov_checked"],
        )

    def feedback(self, s):
        measured = self.measured(s["completed_ns"])
        if measured is None:
            if task_now(self.runtime.now) - s["measurement_started"] >= 1.0:
                self.stop(
                    s,
                    "source_evidence_unavailable",
                    detail="fresh_completed_joint_state_missing",
                )
            return
        q, t = measured
        end = float(
            self.node._per_sensor_runtime._fov_objective(
                cell_center(s["identity"]["cell"]) + CORNERS, q, s["sensor"]
            )
        )
        if not np.isfinite(end):
            self.stop(
                s, "source_evidence_unavailable", detail="nonfinite_completed_margin"
            )
            return
        with self.lock:
            if self.active is not s or s["state"] != "measuring" or not self.current(s):
                return
            s["state"] = "await_ready"
            s["stage_wall"] = task_now(self.runtime.now)
            s["weak"] = s["weak"] + 1 if end - s["start_margin"] < GAIN - 1e-10 else 0
            s["measured_end_margin"] = end
            counts = {k: s["counts"][k] for k in (*RAY_COUNTS, "verified_head_frames")}
            stamps = dict(s["committed"])
        self.log(
            "step_measurement",
            **s["identity"],
            step=s["step"],
            sensor_id=s["sensor"],
            seed_q=s["seed_q"].tolist(),
            end_q=q.tolist(),
            seed_stamp_ns=s["seed_stamp"],
            measured_stamp_ns=t,
            completed_stamp_ns=s["completed_ns"],
            start_margin_m=s["start_margin"],
            end_margin_m=end,
            actual_gain_m=end - s["start_margin"],
            **stamps,
            counts=counts,
        )
        extra = (
            {"packet_stamp_ns": s["last_endpoint_packet_ns"]}
            if counts.get("source_hits", 0) and "last_endpoint_packet_ns" in s
            else {}
        )
        self.transmit(
            s,
            "chain_feedback",
            end_margin_m=end,
            measured_stamp_ns=t,
            **extra,
            **{k: counts.get(k, 0) for k in RAY_COUNTS},
        )

    def poll(self):
        with self.lock:
            s = self.active
        if s is None:
            return False
        if s["state"] == "await_stop":
            if task_now(self.runtime.now) - s["stop_started"] > 3.0:
                self.finish(s, "native_stop_ack_timeout_" + s["stop_reason"])
            return True
        if not self.current(s):
            self.stop(s, "token_invalid")
            return True
        try:
            if s["state"] == "generating":
                if task_now(self.runtime.now) - s["generation_started_wall"] > 6.0:
                    self.stop(s, "generation_expired")
                else:
                    self.generate(s)
            elif s["state"] == "measuring":
                self.feedback(s)
            elif (
                s["state"] in ("await_accept", "await_ready")
                and task_now(self.runtime.now) - s["stage_wall"] > 3.0
            ):
                self.stop(
                    s, "source_evidence_unavailable", detail="native_" + s["state"]
                )
        except Exception as exc:
            self.stop(
                s,
                "source_evidence_unavailable",
                detail=type(exc).__name__ + ":" + str(exc),
            )
        return True


def assemble(runtime):
    import rospy
    from sensor_msgs.msg import PointCloud2
    from std_msgs.msg import String

    chain = LocalObservationChain(
        runtime, env_cell(os.environ.get("CARE_LOCAL_OBSERVATION_CHAIN_CELL"))
    )
    chain.subscribers = [
        rospy.Subscriber(
            "/care_planner/perception/task_tof_ray_observations",
            PointCloud2,
            chain.raw.cloud,
            queue_size=8,
            buff_size=2**23,
        ),
        rospy.Subscriber(
            "/care_planner/perception/tof_ray_observations/source_provenance",
            String,
            chain.raw.provenance,
            queue_size=32,
        ),
    ]
    chain.log(
        "configured",
        requested_cell=chain.requested,
        step_limit_rad=STEP,
        proposal_limit_rad=PROPOSAL_LIMIT,
        minimum_gain_m=GAIN,
        full_fov_margin_m=NEAR,
        target_scope="original_live_obligation",
        raw_cloud=chain.subscribers[0].resolved_name,
        source=chain.subscribers[1].resolved_name,
    )
    return chain

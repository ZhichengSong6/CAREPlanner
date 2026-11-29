"""Apply the archived native final GCDF and exact VBC nodes to D3 routes on a private master.

The map is frozen at the historical failure. Synthetic rest-to-rest motion is an
offline reachability probe; receipts here describe only the input joint curve.
"""

import argparse
import ast
import contextlib
import csv
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np

from observation_feasibility import (
    CASE,
    FrozenObservation,
    kernel,
    read,
    replay,
    save,
    sha,
)
from observation_routes import frozen_imports
from audit_mount_envelope import open_bag
from unknown_distance_tracking import RAY_TOPIC


def native_parameters(rt):
    import roslaunch

    for log in sorted(rt.glob("outputs/cdf_model_ab/*ros_logs/*/roslaunch-*.log")):
        with log.open() as f:
            raw = next(
                (
                    l.split("starting with args ", 1)[1]
                    for l in f
                    if "starting with args " in l and "phaseC4_4" in l
                ),
                None,
            )
        if raw:
            break
    else:
        raise ValueError("Original controlled roslaunch invocation is missing")
    args = ast.literal_eval(raw)
    cfg = roslaunch.config.load_config_default(
        [(str(rt / "src/egocentric_arm_planner/launch" / args[2]), args[3:])],
        None,
        verbose=False,
    )
    return cfg, dict(argv=args, source_sha=sha(log))


def evidence(s, root):
    r = s.results
    body = read(r / "repeated_body" / (s.row["tag"] + "_whole_body.json"))
    with np.load(r / "repeated_body" / (s.row["tag"] + "_first_free.npz")) as meta:
        prior = meta["initial_allowed"].astype(float)
    seen = np.full(len(prior), -1.0)
    with ZipFile(s.archive) as z:
        payload = z.read(body["raw_bag_source"]["archive_member"])
    with open_bag(payload) as bag:
        for _, msg, at in bag.read_messages(topics=[RAY_TOPIC]):
            available = max(msg.header.stamp.to_nsec(), at.to_nsec())
            if available > s.row["at_ns"]:
                continue
            free, hits = replay.integrate(replay.array(msg))
            seen[free] = np.maximum(seen[free], available * 1e-9)
            np.maximum.at(seen, hits, available * 1e-9)
    age = np.where(seen >= 0, s.row["at_ns"] * 1e-9 - seen, np.inf)
    conf = np.maximum(prior, np.exp(-age / 100.0))
    if not np.array_equal((conf > 0.5) | (s.grid == 2), s.grid != 1):
        raise ValueError("Frozen replay changed the recorded binary map")
    return prior, age, conf


def curves(start, end, step=0.05):
    """Bounded quintic using the recorded nominal 0.5 rad/s²; each piece ends at rest with hold."""
    knots = np.linspace(
        start, end, max(1, int(np.ceil(max(abs(end - start)) / step))) + 1
    )
    for q0, q1 in zip(knots, knots[1:]):
        d = q1 - q0
        travel = max(1e-3, max(abs(d)))
        duration = max(1.875 * travel / 0.15, np.sqrt(5.774 * travel / 0.5))
        times = np.linspace(0.0, duration, 21)
        u = times / duration
        p = q0 + (10 * u**3 - 15 * u**4 + 6 * u**5)[:, None] * d
        v = ((30 * u**2 - 60 * u**3 + 30 * u**4) / duration)[:, None] * d
        a = ((60 * u - 180 * u**2 + 120 * u**3) / duration**2)[:, None] * d
        yield (
            np.r_[times, duration + 0.10],
            np.vstack([p, p[-1]]),
            np.vstack([v, v[-1]]),
            np.vstack([a, a[-1]]),
        )


def measured_brake(q, v):
    t_end = abs(v) / 0.5
    t = np.unique(
        np.r_[np.linspace(0.0, max(0.001, t_end.max()), 12), t_end, t_end.max() + 0.10]
    )
    dt = np.minimum(t[:, None], t_end)
    p = q + v * dt - np.sign(v) * 0.25 * dt**2
    speed = v - np.sign(v) * 0.5 * dt
    a = np.where(t[:, None] < t_end, -np.sign(v) * 0.5, 0.0)
    return t, p, speed, a


def summarize_vbc(msg):
    fields = dict(re.findall(r"\b(\w+)=([^ ]+)", msg.data))
    raw = fields.get("vbc_evidence", "")
    try:
        w = json.loads(raw)
    except ValueError:
        w = {}

    def integer(key, default=-1):
        try:
            return int(fields[key])
        except (KeyError, ValueError):
            return default

    count = integer("violation_count")
    explicit = (
        fields.get("has_violation") in ("0", "1")
        and count >= 0
        and (fields["has_violation"] == "1") == (count > 0)
    )
    return dict(
        success=fields.get("success") == "1" and explicit,
        violation=fields.get("has_violation") != "0",
        reason=fields.get("reason"),
        n=count,
        unified_check=fields.get("unified_check"),
        subcondition=fields.get("state_evidence_subcondition"),
        unified_envelope_sha256=fields.get("unified_envelope_sha256"),
        map_stamp_ns=fields.get("map_stamp_ns"),
        session=fields.get("context_request_session"),
        sequence=integer("context_request_sequence"),
        stamp=integer("trajectory_stamp_ns", 0),
        leading_witness=[
            {
                k: v.get(k)
                for k in (
                    "point",
                    "sweeping_link",
                    "source_collision_name",
                    "sweep_s",
                    "primitive_signed_distance_m",
                    "confidence",
                    "refinement_status",
                )
            }
            for v in w.get("violations", [])[:2]
        ],
    )


class OfflineGates:
    def __init__(
        self,
        scene,
        root,
        out,
        work,
        stack,
        *,
        source_environment=None,
        frozen_evidence=None,
        tracking_grid=None,
        selector=None,
        overrides=None,
    ):
        import rospy
        from sensor_msgs.msg import JointState, PointCloud2, PointField
        from std_msgs.msg import Header, String
        from trajectory_msgs.msg import JointTrajectory
        from care_collision_cdf.msg import CollisionCDFConstraintBatch
        from care_confidence_map.srv import QueryConfidence, QueryConfidenceResponse
        from occupied_clearance import occupied_violations

        self.rospy = rospy
        self.s = scene
        self.occupied_guard = occupied_violations
        self.gc = {}
        self.vb = {}
        self.stack = stack
        self.cfg, self.provenance = native_parameters(scene.runtime)

        def launch(command, name, env):
            fp = stack.enter_context((work / (name + ".log")).open("w"))
            child = subprocess.Popen(
                command,
                stdout=fp,
                stderr=subprocess.STDOUT,
                env=env,
                start_new_session=True,
            )

            def reap():
                if child.poll() is None:
                    os.killpg(child.pid, signal.SIGTERM)
                    try:
                        child.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        os.killpg(child.pid, signal.SIGKILL)
                        child.wait()

            stack.callback(reap)
            return child

        cfg = self.cfg
        env = os.environ.copy()
        source = (
            source_environment
            if source_environment is not None
            else read(
                scene.results
                / "window_inputs"
                / scene.row["tag"]
                / "baseline/runs"
                / (scene.row["tag"] + ".json")
            )["actual_environment"]
        )
        for key, value in source.items():
            if str(value).lower() in ("true", "false", "enforce"):
                env[key] = str(value)
        env.update(overrides or {})
        if env.get("CARE_VBC_UNKNOWN_POLICY") != "enforce":
            raise ValueError("UNKNOWN must be enforced")
        if env.get("CARE_EXECUTABLE_TASK_RESEARCH") != "true":
            raise ValueError("Frozen experiment's final GCDF contract differs")

        def parameter(name, default):
            item = cfg.params.get("/optimized_trajectory_continuity/" + name)
            return float(item.value) if item else default

        self.learned_margin = parameter("final_gcdf_safety_margin", 0.0)
        self.volume_margin = parameter("final_occupied_hard_margin_m", 0.0)
        self.map_resolution = parameter("final_occupied_resolution_m", 0.05)
        self.provenance.update(
            occupied_gcdf_margin_m=self.learned_margin,
            occupied_geometry_margin_m=self.volume_margin,
            occupied_resolution_m=self.map_resolution,
            unknown_policy=env["CARE_VBC_UNKNOWN_POLICY"],
            executable_task_research=True,
        )
        env["ROS_HOME"] = str(work / "ros_home")
        env["ROS_LOG_DIR"] = str(work / "roslogs")
        for k in ("ROS_HOME", "ROS_LOG_DIR"):
            os.environ[k] = env[k]
            Path(env[k]).mkdir(exist_ok=True)
        with socket.socket() as so:
            so.bind(("127.0.0.1", 0))
            port = so.getsockname()[1]
        env["ROS_MASTER_URI"] = f"http://127.0.0.1:{port}"
        os.environ["ROS_MASTER_URI"] = env["ROS_MASTER_URI"]
        env["ROS_IP"] = "127.0.0.1"
        os.environ["ROS_IP"] = "127.0.0.1"
        master = launch(["roscore", "-p", str(port)], "master", env)
        import xmlrpc.client

        for _ in range(100):
            if master.poll() is not None:
                raise RuntimeError("Private roscore exited during startup")
            try:
                if (
                    xmlrpc.client.ServerProxy(env["ROS_MASTER_URI"]).getPid("/offline")[
                        0
                    ]
                    == 1
                ):
                    break
            except OSError:
                pass
            time.sleep(0.05)
        else:
            raise RuntimeError("Private roscore did not start")
        rospy.init_node(
            "observation_feasibility_replay", anonymous=False, disable_signals=True
        )
        rospy.set_param("/use_sim_time", False)
        nodes = [
            n
            for n in cfg.nodes
            if n.name == "c5_4_local_scp_cdf_selector"
            or n.namespace == "/final_executable_gcdf_pair_export/"
            or (n.name == "trajectory_vbc_selector_node" and n.namespace == "/")
        ]
        if len(nodes) != 3:
            raise RuntimeError([(n.name, n.namespace) for n in nodes])
        addresses = [n.namespace + n.name + "/" for n in nodes]
        sock = work / "cdf.sock"
        for name, pr in cfg.params.items():
            if not any(name.startswith(a) for a in addresses):
                continue
            value = pr.value
            if name.endswith("/gpu_socket"):
                value = str(sock)
            if name.endswith("/output_jsonl"):
                value = str(work / "selector.jsonl")
            rospy.set_param(name, value)
        with ZipFile(scene.archive) as z:
            attest = json.loads(z.read("root/cdf_model_attestation.json"))
        cp = Path(attest["checkpoint"])
        if sha(cp) != attest["checkpoint_sha256"]:
            raise ValueError("Model hash differs")
        env["CARE_CDF_MODEL_BINDING"] = source["CARE_CDF_MODEL_BINDING"]
        self.provenance.update(
            model=attest["checkpoint_sha256"],
            activation=attest["activation"],
            map_sha256=scene.grid_sha,
            nodes=[(n.name, n.type, n.remap_args) for n in nodes],
        )
        executable = str(Path.home() / "miniconda3/envs/viscdf/bin/python")
        gpu = launch(
            [
                executable,
                "-B",
                str(
                    scene.runtime
                    / "src/care_collision_cdf/scripts/collision_cdf_gpu_worker.py"
                ),
                "--checkpoint",
                str(cp),
                "--checkpoint-key",
                str(attest["checkpoint_key"]),
                "--activation",
                attest["activation"],
                "--expected-checkpoint-sha256",
                attest["checkpoint_sha256"],
                "--model-attestation",
                str(work / "attestation.json"),
                "--domain-audit",
                str(work / "domains.jsonl"),
                "--device",
                "cuda",
                "--socket",
                str(sock),
                "--max-pairs",
                "8000",
            ],
            "gpu",
            env,
        )
        for _ in range(400):
            if sock.exists():
                break
            if gpu.poll() is not None:
                raise RuntimeError("GPU worker exited; inspect gpu.log")
            time.sleep(0.05)
        else:
            raise RuntimeError("GPU worker readiness timeout")
        self.frozen_prior, age, conf = (
            frozen_evidence if frozen_evidence is not None else evidence(scene, root)
        )
        self.conf = conf
        self.age = age
        self.ref_wall = rospy.Time.now().to_sec()
        self.query_count = 0

        def query(req):
            xyz = np.asarray([[p.x, p.y, p.z] for p in req.points]).reshape(-1, 3)
            ijk = np.rint((xyz - replay.LO) / 0.05).astype(int)
            inside = np.all((ijk >= 0) & (ijk < replay.SHAPE), axis=1)
            ids = np.ravel_multi_index(
                np.clip(ijk, 0, replay.SHAPE - 1).T, tuple(replay.SHAPE)
            )
            now = rospy.Time.now()
            reply = QueryConfidenceResponse()
            reply.inside_map = inside.astype("uint8").tobytes()
            reply.confidence = np.where(inside, conf[ids], 0.0).tolist()
            reply.current_visibility = [0.0] * len(ids)
            reply.evidence_instance = scene.grid_sha
            reply.evidence_revision = 1
            reply.evidence_stamp = now
            reply.evidence_occupancy = np.where(
                inside, scene.grid[ids] == 2, 0.0
            ).tolist()
            reply.evidence_prior = np.where(
                inside, self.frozen_prior[ids], 0.0
            ).tolist()
            reply.evidence_last_seen_s = np.where(
                inside & np.isfinite(age[ids]), now.to_sec() - age[ids], -1.0
            ).tolist()
            self.query_count += 1
            return reply

        self.service = rospy.Service(
            "/care_planner/confidence_map/query", QueryConfidence, query
        )
        self.mp = rospy.Publisher(
            "/care_planner/confidence_map/points", PointCloud2, queue_size=1, latch=True
        )
        data = np.column_stack(
            [replay.COORDS, conf, np.zeros(len(conf)), scene.grid == 2]
        ).astype("<f4")
        self.cloud = PointCloud2(
            header=Header(frame_id="base_link"),
            height=1,
            width=len(data),
            is_bigendian=False,
            fields=[
                PointField(name=k, offset=4 * i, datatype=PointField.FLOAT32, count=1)
                for i, k in enumerate(
                    ("x", "y", "z", "confidence", "current_visibility", "occupancy")
                )
            ],
            point_step=24,
            row_step=24 * len(data),
            data=data.tobytes(),
            is_dense=True,
        )
        self.gp = rospy.Publisher(
            "/care_planner/final_gcdf/query_trajectory", JointTrajectory, queue_size=3
        )
        self.vp = rospy.Publisher(
            "/care_planner/optimized_trajectory", JointTrajectory, queue_size=3
        )
        self.context = rospy.Publisher(
            "/care_planner/optimized_trajectory/initial_shell_context",
            String,
            queue_size=4,
        )
        self.joints = rospy.Publisher(
            "/care_arm/joint_states", JointState, queue_size=2
        )
        self.control = rospy.Publisher(
            "/care_arm/arm_group_velocity_controller/command_stamped",
            JointState,
            queue_size=2,
        )
        with ZipFile(scene.archive) as z:
            lines = z.read("run/actuator_command.csv").decode().splitlines()
            header = next(i for i, l in enumerate(lines) if l.startswith("%time,"))
            source = max(
                (
                    r
                    for r in csv.DictReader(lines[header:])
                    if r["%time"].isdigit() and int(r["%time"]) <= scene.row["at_ns"]
                ),
                key=lambda r: int(r["%time"]),
            )
            self.u0 = np.asarray(
                [float(source["field.data" + str(i)]) for i in range(7)]
            )
        self.provenance.update(
            first_command_receipt_ns=source["%time"],
            first_command=self.u0,
            later_states="ideal holding at each hypothetical audited waypoint, 100 Hz private clock",
        )
        self.state = (scene.q0, scene.dq, self.u0)

        if tracking_grid is not None:
            from monitor_grid_replay import GRID

            self.tracking = rospy.Publisher(GRID, PointCloud2, queue_size=1, latch=True)

        def fresh(_):
            q, v, u = self.state
            now = rospy.Time.now()
            if tracking_grid is not None:
                tracking_grid.header.stamp = now
                self.tracking.publish(tracking_grid)
            self.joints.publish(
                JointState(
                    header=Header(stamp=now),
                    name=scene.body.joints,
                    position=q,
                    velocity=v,
                )
            )
            self.control.publish(
                JointState(header=Header(stamp=now), name=scene.body.joints, velocity=u)
            )

        self.state_timer = rospy.Timer(rospy.Duration(0.010), fresh)
        stack.callback(self.state_timer.shutdown)
        self.bs = rospy.Subscriber(
            "/care_planner/final_gcdf/constraint_batch",
            CollisionCDFConstraintBatch,
            lambda m: self.gc.__setitem__(m.header.stamp.to_nsec(), m),
            queue_size=10,
        )

        def cb(m):
            row = summarize_vbc(m)
            if row["stamp"] > 0:
                self.vb[row["stamp"]] = row

        self.vs = rospy.Subscriber(
            "/care_planner/candidate_vbc/summary", String, cb, queue_size=8
        )
        for node in nodes:
            binary = scene.runtime / "devel/lib" / node.package / node.type
            if selector is not None and node.name == "trajectory_vbc_selector_node":
                binary = selector
            if not binary.is_file():
                raise ValueError(str(binary))
            launch(
                [str(binary), "__name:=" + node.name, "__ns:=" + node.namespace]
                + [a + ":=" + b for a, b in node.remap_args],
                node.name,
                env,
            )
        for _ in range(200):
            if (
                min(
                    self.gp.get_num_connections(),
                    self.vp.get_num_connections(),
                    self.mp.get_num_connections(),
                    self.context.get_num_connections(),
                )
                > 0
            ):
                break
            time.sleep(0.05)
        else:
            raise RuntimeError("Native node subscription missing")
        self.cloud.header.stamp = rospy.Time.now()
        self.mp.publish(self.cloud)
        time.sleep(0.15)
        self.seq = 0

    def evaluate(self, curve):
        from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
        from occupied_approach_execution import (
            approaching_wrist_cells,
            OccupiedApproach,
        )
        from optimized_trajectory_continuity_node import (
            OptimizedTrajectoryContinuityNode,
        )
        from initial_shell_recovery import context
        from scipy.spatial import cKDTree
        from known_ground import load_robot_frames

        rospy = self.rospy
        if not hasattr(self, "wrist"):
            kin = SimpleNamespace()
            _, _, kin.frames, kin.rotations = load_robot_frames(str(self.s.body.path))
            self.wrist = SimpleNamespace(
                task_model=SimpleNamespace(kinematics=kin),
                primitives=[
                    p
                    for p in self.s.body.primitives
                    if p["link"].startswith("wrist_link")
                ],
            )
            self.tree = cKDTree(replay.COORDS)
        ts, q, dq, ddq = curve
        self.seq += 1
        self.cloud.header.stamp = rospy.Time.now()
        self.mp.publish(self.cloud)
        jt = JointTrajectory()
        jt.header.stamp = rospy.Time.now()
        jt.header.frame_id = "base_link"
        jt.joint_names = self.s.body.joints
        jt.header.seq = self.seq
        for t, pos, v, a in zip(ts, q, dq, ddq):
            jt.points.append(
                JointTrajectoryPoint(
                    positions=pos,
                    velocities=v,
                    accelerations=a,
                    time_from_start=rospy.Duration.from_sec(float(t)),
                )
            )
        self.state = (
            q[0],
            dq[0],
            self.u0 if np.array_equal(q[0], self.s.q0) else dq[0],
        )
        time.sleep(0.022)
        jt.header.stamp = rospy.Time.now()
        stamp = jt.header.stamp.to_nsec()
        self.context.publish(
            context(
                jt,
                stamp + 400_000_000,
                False,
                [0.5] * 7,
                0.05,
                20,
                request_session="frozen-d3",
                request_sequence=self.seq,
            )
        )
        self.gp.publish(jt)
        self.vp.publish(jt)
        for _ in range(400):
            if stamp in self.gc and stamp in self.vb:
                break
            time.sleep(0.01)
        if stamp not in self.gc or stamp not in self.vb:
            raise RuntimeError(
                "Missing native receipt for %d; GCDF=%s VBC=%s"
                % (stamp, stamp in self.gc, stamp in self.vb)
            )
        msg = self.gc.pop(stamp)
        vbc = self.vb.pop(stamp)
        g, min_geo = self.occupied_guard(msg, self.map_resolution, self.volume_margin)
        types = np.asarray(list(msg.source_type), dtype=np.uint8)
        d = np.asarray(msg.distance)
        if (
            len(types) != len(d)
            or len(d) != msg.num_pairs
            or not np.all(np.isin(types, [0, 1]))
            or not np.all(np.isfinite(d))
        ):
            raise ValueError("Malformed native GCDF result")
        occ = types == 1
        if vbc["session"] != "frozen-d3" or vbc["sequence"] != self.seq:
            raise ValueError(f"Unmatched VBC audit of request {self.seq}: {vbc}")
        learned = float(d[occ].min()) if occ.any() else None
        node = OptimizedTrajectoryContinuityNode.__new__(
            OptimizedTrajectoryContinuityNode
        )
        now = rospy.Time.now()
        node._latest_measured_stamp_ns = now.to_nsec()
        node._latest_measured_q_by_name = dict(zip(jt.joint_names, q[0]))
        node._latest_measured_velocity_by_name = dict(zip(jt.joint_names, dq[0]))
        node.repair_acceleration_limits = self.cfg.params[
            "/optimized_trajectory_continuity/repair_acceleration_limits"
        ].value
        _, sweep = OccupiedApproach._sweep(
            SimpleNamespace(node=node, names=jt.joint_names), jt, 0.0, now
        )
        wrist_ids = approaching_wrist_cells(
            self.wrist,
            q[0],
            sweep,
            replay.COORDS,
            self.tree,
            0.5 * np.sqrt(3) * 0.05 + 0.020,
        )
        hit = wrist_ids[self.s.grid[wrist_ids] == 2]
        out = dict(
            stamp=stamp,
            pairs=int(msg.num_pairs),
            occupied_pairs=int(occ.sum()),
            hard_learned_min=learned,
            occupied_volume_min_m=min_geo if np.isfinite(min_geo) else None,
            occupied_volume_rejects=len(g),
            wrist_occupied_cells=replay.COORDS[hit[:8]],
            final_gcdf_pass=not len(g)
            and (learned is None or learned >= self.learned_margin),
            vbc=vbc,
            q0=q[0],
            q1=q[-1],
        )
        out["passed"] = (
            out["final_gcdf_pass"]
            and not len(hit)
            and vbc["success"]
            and not vbc["violation"]
        )
        return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--target", type=int, required=True)
    p.add_argument("--scratch", type=Path, required=True)
    a = p.parse_args()
    root = a.workspace.resolve()
    dest = a.output.resolve()
    work = a.scratch.resolve()
    work.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="run_", dir=work))
    i = a.target
    meta = read(dest / ("pose_%d.json" % i))
    r = meta["target"]
    s = FrozenObservation(root, r, kernel(root, root / ".runtime_tmp/c614d3"))
    os.environ["ROS_PACKAGE_PATH"] = (
        str(s.runtime / "src") + ":" + os.environ.get("ROS_PACKAGE_PATH", "")
    )
    dist = s.runtime / "devel/lib/python3/dist-packages"
    sys.path.insert(0, str(dist))
    os.environ["PYTHONPATH"] = str(dist) + ":" + os.environ.get("PYTHONPATH", "")
    os.environ["LD_LIBRARY_PATH"] = (
        str(s.runtime / "devel/lib") + ":" + os.environ.get("LD_LIBRARY_PATH", "")
    )
    frozen_imports(s)
    original = read(dest / ("roadmap_%d.json" % i))
    candidates = []
    for n, row in enumerate(original["routes"]):
        if row["returned_route"]:
            q = np.asarray(row["search"]["route"]["terminal"])
            m = s.margins(q)[0]
            for h in np.flatnonzero(m >= 0):
                los = s.line_of_sight(q, h)
                if any(
                    los[k]
                    for k in (
                        "center_occupied",
                        "center_self",
                        "corners_self",
                        "corners_occupied",
                    )
                ):
                    continue
                candidates.append(
                    (
                        n,
                        "native_roadmap",
                        int(h),
                        row["search"]["route"]["waypoints"],
                        q.tolist(),
                    )
                )
                break
        q = np.array(row["q_target"])
        m = s.margins(q)[0]
        if max(m) >= 0 and original["straight_edges"][n]["passed"]:
            for h in np.argsort(-m):
                if m[h] < 0:
                    break
                los = s.line_of_sight(q, h)
                if not any(
                    los[k]
                    for k in (
                        "center_occupied",
                        "center_self",
                        "corners_self",
                        "corners_occupied",
                    )
                ):
                    candidates.append((n, "direct", int(h), [q.tolist()], q.tolist()))
                    break
    data = dict(
        target=r,
        qualified=[],
        attempts=[],
        frozen_roadmap_inputs=len(original["routes"]),
        optical_routes=len(candidates),
        stage="native_validation",
    )
    out = dest / ("native_%d.json" % i)
    if not candidates:
        save(out, data)
        return
    with contextlib.ExitStack() as stack:
        gates = OfflineGates(s, root, dest, work, stack)
        data["native"] = gates.provenance
        # All candidates have a valid optical endpoint. Try the shortest adequate native route first.
        for n, kind, h, via, endpoint in sorted(
            candidates,
            key=lambda x: (x[1] != "native_roadmap", max(abs(np.array(x[4]) - s.q0))),
        ):
            row = dict(candidate=n, method=kind, sensor=h, q_target=endpoint, steps=[])
            data["attempts"].append(row)
            initial = measured_brake(s.q0, s.dq)
            q = initial[1][-1]
            row["initial_measured_brake"] = gates.evaluate(initial)
            for goal in via:
                if not row["initial_measured_brake"]["passed"]:
                    break
                for curve in curves(q, np.asarray(goal)):
                    summary = gates.evaluate(curve)
                    row["steps"].append(summary)
                    if not summary["passed"]:
                        break
                if row["steps"] and not row["steps"][-1]["passed"]:
                    break
                q = np.asarray(goal)
            row["reached"] = bool(row["steps"]) and all(
                z["passed"] for z in row["steps"]
            )
            if row["reached"]:
                data["qualified"].append(
                    dict(
                        candidate=n,
                        method=kind,
                        sensor=h,
                        q=endpoint,
                        steps=len(row["steps"]),
                    )
                )
            data["query_count"] = gates.query_count
            save(out, data)
            # The existence threshold needs one full receipt chain. Preserve all other candidates as screened.
            if row["reached"]:
                break
    data["stage"] = "finished"
    save(out, data)


if __name__ == "__main__":
    main()

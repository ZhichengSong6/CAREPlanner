"""Frozen-map, read-only replay of the production certification service and native GCDF."""

import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
from slow_motion_attribution import STUDY, archive_case, read
from calibrate_tracking_envelope import save_json
from audit_mount_envelope import open_bag
from monitor_grid_replay import GRID
from install_certified_path import SERVICE, generate


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def start(stack, cmd, env, log):
    f = stack.enter_context(log.open("w"))
    p = subprocess.Popen(cmd, env=env, stdout=f, stderr=f, start_new_session=True)

    def stop():
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGTERM)
            try:
                p.wait(5)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
                p.wait()

    stack.callback(stop)
    return p


def main(root, output, model, library, repeats):
    base = root / STUDY
    r8 = base / "612_round8/h4"
    checkout = Path(__file__).resolve().parents[2]
    tags = [f"c617g5finalclutter{i}" for i in (1, 2, 3)]
    rt = root / ".runtime_tmp" / tags[0] / "baseline/fixed/runtime"
    source = read(r8 / "source_height_clutter.json")["source_windows"]
    native_sources = rt / "src"
    attestation = read(
        next(rt.glob("outputs/c5_5_vbc_gcdf_regime/*/cdf_model_attestation.json"))
    )
    checkpoint = Path(attestation["checkpoint"])
    if sha(checkpoint) != attestation["checkpoint_sha256"]:
        raise ValueError("Frozen learned GCDF checkpoint has changed")
    output.mkdir(parents=True, exist_ok=True)
    manifests = output / "profiles"
    manifests.mkdir(exist_ok=True)
    with ExitStack() as stack:
        tmp = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="c619_")))
        generate(tmp / "py", checkout / SERVICE)
        sys.path[:0] = [
            str(tmp / "py"),
            str(checkout / "src/egocentric_arm_planner/scripts"),
            str(checkout / "scripts"),
        ]
        with socket.socket() as available:
            available.bind(("127.0.0.1", 0))
            port = available.getsockname()[1]
        os.environ.update(
            ROS_MASTER_URI=f"http://127.0.0.1:{port}",
            ROS_IP="127.0.0.1",
            ROS_LOG_DIR=str(tmp / "logs"),
            ROS_HOME=str(tmp / "ros"),
            CARE_CERTIFIED_SRV_ROOT=str(tmp / "py"),
            CARE_CERTIFIED_SPEED_PROFILE="true",
            CARE_UNIFIED_MARGIN="true",
            CARE_SPEED_CAP_FROM_ENVELOPE="true",
            CARE_PHASE_ENVELOPE="false",
            CARE_UNKNOWN_HARD_FLOOR_M="0.005",
            CARE_CERTIFIED_REFERENCE_LIBRARY=str(library),
            CARE_BRAKE_START_ENVELOPE_FILE=str(model),
            CARE_UNIFIED_COLLISION_URDF=str(
                native_sources
                / "arm_description/urdf/Arm_with_self_filter_collision.urdf"
            ),
            CARE_TRACKING_ENVELOPE_FILE=str(
                base / "612_round5/e1/tracking_envelope.json"
            ),
            CARE_NATIVE_VIEW_SELECTION="true",
            CARE_VBC_UNKNOWN_POLICY="enforce",
        )
        env = os.environ.copy()
        import rospy, rosgraph
        from certified_path_runtime import Executor, CertifyPath, TOPIC, message
        from certified_path_contract import verify_segment
        from sensor_msgs.msg import PointCloud2
        from observation_native_replay import native_parameters
        from care_collision_cdf.srv import QueryCollisionCDFPairs
        from geometry_msgs.msg import Point

        cfg, _ = native_parameters(rt)
        gcdf_margin = float(
            cfg.params[
                "/optimized_trajectory_continuity/final_gcdf_safety_margin"
            ].value
        )
        start(stack, ["roscore", "-p", str(port)], env, output / "roscore.log")
        until = time.monotonic() + 12
        while not rosgraph.is_master_online() and time.monotonic() < until:
            time.sleep(0.05)
        rospy.init_node(
            "certified_profile_replay", anonymous=True, disable_signals=True
        )
        sock = tmp / "gpu.sock"
        gpu = start(
            stack,
            [
                str(Path.home() / "miniconda3/envs/viscdf/bin/python"),
                "-B",
                str(
                    native_sources
                    / "care_collision_cdf/scripts/collision_cdf_gpu_worker.py"
                ),
                "--checkpoint",
                str(checkpoint),
                "--checkpoint-key",
                str(attestation["checkpoint_key"]),
                "--activation",
                attestation["activation"],
                "--expected-checkpoint-sha256",
                attestation["checkpoint_sha256"],
                "--model-attestation",
                str(output / "cdf_replay_attestation.json"),
                "--domain-audit",
                str(output / "cdf_domain.jsonl"),
                "--device",
                "cuda",
                "--socket",
                str(sock),
                "--max-pairs",
                "8000",
            ],
            env,
            output / "gpu.log",
        )
        until = time.monotonic() + 18
        while not sock.exists() and time.monotonic() < until:
            if gpu.poll() is not None:
                raise RuntimeError("GCDF worker exited: " + str(output / "gpu.log"))
            time.sleep(0.05)
        selector_name = "c5_4_local_scp_cdf_selector"
        node = next(n for n in cfg.nodes if n.name == selector_name)
        binary = rt / "devel/lib" / node.package / node.type
        for name, value in cfg.params.items():
            if name.startswith("/" + selector_name + "/"):
                rospy.set_param(name, value.value)
        rospy.set_param("/" + selector_name + "/gpu_socket", str(sock))
        rospy.set_param(
            "/" + selector_name + "/output_jsonl", str(output / "preview_pairs.jsonl")
        )
        start(
            stack,
            [str(binary), "__name:=" + selector_name],
            env,
            output / "selector.log",
        )
        service = "/care_planner/collision_cdf/query_pairs"
        rospy.wait_for_service(service, timeout=15)
        preview = rospy.ServiceProxy(service, QueryCollisionCDFPairs)
        warm = preview([Point(0.0, 0.0, 0.5)], [0.0] * 7, 1)
        if not warm.success:
            raise RuntimeError("Reference GCDF not ready")
        owner = Executor(
            SimpleNamespace(
                final_gcdf_safety_margin=gcdf_margin, input_topic="/archived/raw"
            )
        )
        proxy = rospy.ServiceProxy(
            TOPIC + "/certify_path", CertifyPath, persistent=True
        )
        grids = rospy.Publisher(GRID, PointCloud2, queue_size=1, latch=True)
        roles = []
        for tag, meta in zip(tags, source):
            stamp = meta["grid_header_ns"]
            _, archive, _ = archive_case(root, tag)
            with ZipFile(archive) as z:
                data = z.read("run/geometry_observations.bag")
            with open_bag(data) as bag:
                grid = next(m for _,m,_ in bag.read_messages(topics=[GRID]) if m.header.stamp.to_nsec()==stamp)
            grids.publish(grid)
            until = time.monotonic() + 3
            while stamp not in owner.grids and time.monotonic() < until:
                time.sleep(0.005)
            if owner.grids[stamp][1] != meta["map_state_sha256"]:
                raise ValueError("Archived grid identity mismatch")
            start_q = meta["q"]
            target = read(
                r8 / "height_clutter/source_paired" / ("g2_native25_" + tag + ".json")
            )["steps"][0]["q_end"]
            for target_id, goal in (
                (20623, target),
                (16937, [0.0, 0.0, 0.4, 0.0, 0.0, 0.0, 0.0]),
            ):
                for index in range(repeats):
                    t = time.monotonic()
                    rep = proxy(start_q, goal, grid.header.stamp)
                    elapsed = time.monotonic() - t
                    detail = json.loads(rep.reason)
                    result = dict(
                        tag=tag,
                        target=target_id,
                        repetition=index + 1,
                        certified=rep.certified,
                        path_id=rep.path_id,
                        server_s=rep.elapsed_wall_s,
                        wire_s=elapsed,
                        detail=detail,
                    )
                    if rep.certified:
                        record = owner.records[rep.path_id]
                        dest = manifests / (tag + "_" + str(target_id) + ".json")
                        if not dest.exists():
                            save_json(dest, record)
                        if dest.exists() and read(dest)["path_id"] != rep.path_id:
                            raise RuntimeError(
                                "Certificate changed on identical inputs"
                            )
                        peaks = [
                            verify_segment(
                                record,
                                dict(part, path_id=rep.path_id),
                                message(part["points"], stamp),
                            )
                            for part in record["segments"]
                        ]
                        result.update(
                            segment_count=len(peaks),
                            prefix_duration_s=sum(
                                p["prefix_s"] for p in record["segments"]
                            ),
                            max_geometry_error_rad=max(peaks),
                            wire_knots=len(rep.path.points),
                        )
                    roles.append(result)
                    print(
                        tag,
                        target_id,
                        index + 1,
                        rep.certified,
                        detail["reason"],
                        round(elapsed, 3),
                        flush=True,
                    )
                save_json(
                    output / "certificate_results.json",
                    dict(
                        gcdf_margin_m=gcdf_margin,
                        model_sha256=sha(model),
                        checkpoint_sha256=sha(checkpoint),
                        native_sha256=sha(library),
                        calls=roles,
                        accepted=sum(c["certified"] for c in roles),
                        wire_p50_p90_s=np.percentile(
                            [c["wire_s"] for c in roles], [50, 90]
                        ).tolist(),
                    ),
                )
        rospy.signal_shutdown("private read-only replay complete")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("workspace", "output", "model", "library"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--repeats", type=int, default=6)
    a = p.parse_args()
    main(
        a.workspace.resolve(),
        a.output.resolve(),
        a.model.resolve(),
        a.library.resolve(),
        a.repeats,
    )

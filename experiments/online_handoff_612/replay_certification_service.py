"""Call the production H3 service on each original G5 map through a private ROS master (no Gazebo)."""

import argparse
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


def main(root, store):
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    base = root / STUDY
    prev = base / "612_round7"
    runtime = root / ".runtime_tmp/c617g5finalclutter1/baseline/fixed/runtime"
    os.environ.update(
        ROS_MASTER_URI="http://127.0.0.1:" + str(port),
        ROS_IP="127.0.0.1",
        CARE_BRAKE_START_ENVELOPE_FILE=str(prev / "g1/brake_start_envelope.json"),
        CARE_UNIFIED_COLLISION_URDF=str(
            runtime / "src/arm_description/urdf/Arm_with_self_filter_collision.urdf"
        ),
        CARE_TRACKING_ENVELOPE_FILE=str(base / "612_round5/e1/tracking_envelope.json"),
    )
    sys.path.insert(
        0,
        str(Path(__file__).resolve().parents[2] / "src/egocentric_arm_planner/scripts"),
    )
    import rospy, rosgraph
    from certified_path_runtime import CertifyPath, Executor, TOPIC
    from sensor_msgs.msg import PointCloud2
    from certified_path_contract import segments, verify_segment
    from certified_path_runtime import message

    master = None
    with tempfile.TemporaryDirectory() as temp:
        os.environ["ROS_LOG_DIR"] = temp
        log = (store / "service_master.log").open("w")
        try:
            master = subprocess.Popen(
                ["roscore", "-p", str(port)],
                stdout=log,
                stderr=log,
                start_new_session=True,
            )
            deadline = time.monotonic() + 12
            while not rosgraph.is_master_online() and time.monotonic() < deadline:
                time.sleep(0.05)
            if not rosgraph.is_master_online():
                raise RuntimeError("private ROS master unavailable")
            rospy.init_node(
                "h3_archived_service_replay", anonymous=True, disable_signals=True
            )
            e = Executor(
                SimpleNamespace(
                    final_gcdf_safety_margin=0.010, input_topic="/private_fixture/raw"
                )
            )
            client = rospy.ServiceProxy(
                TOPIC + "/certify_path", CertifyPath, persistent=True
            )
            grids = rospy.Publisher(GRID, PointCloud2, queue_size=1, latch=True)
            rospy.wait_for_service(TOPIC + "/certify_path", timeout=3)
            results = []
            for i in (1, 2, 3):
                tag = "c617g5finalclutter" + str(i)
                s = read(prev / "g5" / (tag + "_viewpoint.json"))["sessions"][0]
                _, archive, _ = archive_case(root, tag)
                with ZipFile(archive) as z, open_bag(
                    z.read("run/geometry_observations.bag")
                ) as bag:
                    m = next(
                        m
                        for _, m, _ in bag.read_messages(topics=[GRID])
                        if m.header.stamp.to_nsec() == s["frontier_stamp_ns"]
                    )
                grids.publish(m)
                deadline = time.monotonic() + 2
                while (
                    s["frontier_stamp_ns"] not in e.grids
                    and time.monotonic() < deadline
                ):
                    time.sleep(0.005)
                k = [0.0, 0.0, 0.4, 0.0, 0.0, 0.0, 0.0]
                wire = []
                elapsed = []
                v = None
                for _ in range(12):
                    t = time.monotonic()
                    v = client(s["measured_q"], k, m.header.stamp)
                    wire.append(time.monotonic() - t)
                    elapsed.append(v.elapsed_wall_s)
                    if (
                        v.certified
                        or json.loads(v.reason)["reason"] != "start_infeasible"
                    ):
                        raise RuntimeError(v.reason)
                ps = segments([s["measured_q"], k], e.search.table)
                from certified_path_contract import path_record

                path = path_record(
                    [s["measured_q"], k],
                    s["frontier_stamp_ns"],
                    v.map_sha256,
                    e.search.table.sha256,
                )
                deviations = [
                    verify_segment(
                        path, dict(p, path_id=path["path_id"]), message(p["points"], 1)
                    )
                    for p in ps
                ]
                results.append(
                    dict(
                        tag=tag,
                        map_ns=m.header.stamp.to_nsec(),
                        map_sha256=v.map_sha256,
                        full_speed_verdict=json.loads(v.reason),
                        signed_count=0,
                        wire_s=wire,
                        server_s=elapsed,
                        time_parameterization_only_max_error_rad=max(deviations),
                        segments=len(ps),
                    )
                )
            save_json(
                store / "ros_service_replay.json",
                dict(
                    cases=results,
                    total_calls=sum(len(r["wire_s"]) for r in results),
                    p50_p90_rpc_s=np.percentile(
                        [x for r in results for x in r["wire_s"]], [50, 90]
                    ).tolist(),
                    scope="Production ROS service, three archived sensor maps, isolated replay. Accepted G5 paths: 0.",
                ),
            )
        finally:
            if master is not None:
                rospy.signal_shutdown("replay finished")
                os.killpg(master.pid, signal.SIGINT)
                master.wait(timeout=8)
            log.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    main(a.workspace.resolve(), a.output.resolve())

"""Deliver archived G5 native offers, maps and joint states to the H3 owner in memory."""

import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

from audit_mount_envelope import open_bag
from calibrate_tracking_envelope import save_json, sha
from install_certified_path import generate, SERVICE
from monitor_grid_replay import GRID
from slow_motion_attribution import STUDY, archive_case, read


def replay(root, output, phase_envelope=None):
    checkout = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(checkout / "src/egocentric_arm_planner/scripts"))
    old = root / STUDY / "612_round7"
    cfg = root / ".runtime_tmp/c617g5finalclutter1/baseline/fixed/runtime"
    sources = dict(
        CARE_BRAKE_START_ENVELOPE_FILE=str(old / "g1/brake_start_envelope.json"),
        CARE_UNIFIED_COLLISION_URDF=str(
            cfg / "src/arm_description/urdf/Arm_with_self_filter_collision.urdf"
        ),
        CARE_TRACKING_ENVELOPE_FILE=str(
            root / STUDY / "612_round5/e1/tracking_envelope.json"
        ),
    )
    if phase_envelope:
        sources.update(
            CARE_PHASE_ENVELOPE="true", CARE_PHASE_ENVELOPE_FILE=str(phase_envelope)
        )
    with ExitStack() as stack:
        types = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        generate(types, checkout / SERVICE)
        stack.enter_context(
            patch.dict(os.environ, CARE_CERTIFIED_SRV_ROOT=str(types), **sources)
        )
        from certified_path_runtime import (
            Executor,
            JOINTS,
            PLANNED,
            TOPIC,
            VIEW,
            ros_time,
            rospy,
        )
        from sensor_msgs.msg import JointState
        from std_msgs.msg import String

        for name in ("Timer", "Service", "ServiceProxy", "Subscriber", "loginfo"):
            stack.enter_context(patch.object(rospy, name))
        stack.enter_context(
            patch.object(rospy, "get_param", side_effect=lambda key, default: default)
        )
        emitted = {}

        def publisher(topic, *_args, **_kwargs):
            return SimpleNamespace(publish=emitted.setdefault(topic, []).append)

        stack.enter_context(patch.object(rospy, "Publisher", side_effect=publisher))
        clock = stack.enter_context(patch.object(rospy.Time, "now"))
        owner = Executor(
            SimpleNamespace(
                final_gcdf_safety_margin=0.010, input_topic="/private/replay"
            )
        )
        rows = []
        for i in (1, 2, 3):
            tag = "c617g5finalclutter" + str(i)
            log = read(old / "g5" / (tag + "_viewpoint.json"))["sessions"][0]
            offer, grant, grid = None, None, None
            _, archive, _ = archive_case(root, tag)
            with ZipFile(archive) as z, open_bag(
                z.read("run/geometry_observations.bag")
            ) as bag:
                for topic, msg, _ in bag.read_messages(
                    topics=[GRID, VIEW + "/request", VIEW + "/event"]
                ):
                    if (
                        topic == GRID
                        and msg.header.stamp.to_nsec() == log["frontier_stamp_ns"]
                    ):
                        grid = msg
                    if topic == VIEW + "/request":
                        v = json.loads(msg.data)
                        if (
                            v.get("action") == "offer"
                            and v.get("token") == log["token"]
                        ):
                            offer = msg
                    if (
                        topic == VIEW + "/event"
                        and ("observation_token=" + log["token"]) in msg.data
                        and "event=started" in msg.data.split()
                    ):
                        grant = msg
                    if all(x is not None for x in (offer, grant, grid)):
                        break
            if any(x is None for x in (offer, grant, grid)):
                raise ValueError("Incomplete native event/map source for " + tag)
            now = next(
                int(f["ros_ns"]) for f in log["native"] if f["event"] == "started"
            )
            clock.return_value = ros_time(now)
            native = JointState(
                name=list(JOINTS),
                position=log["measured_q"],
                velocity=log["measured_dq"],
            )
            native.header.stamp = ros_time(log["measured_stamp_ns"])
            for values in emitted.values():
                values.clear()
            owner.map_cb(grid)
            owner.joint_cb(native)
            owner.offer_cb(offer)
            owner.native_cb(grant)
            owner.advance(None)
            events = [json.loads(m.data) for m in emitted[TOPIC + "/events"]]
            requests = [json.loads(m.data) for m in emitted[VIEW + "/request"]]
            searched = [e for e in events if e["event"] == "certification"]
            if (
                owner.active is not None
                or emitted[PLANNED]
                or len(searched) != 1
                or searched[0]["reason"]
                != (
                    "certified_phase_without_evidence"
                    if phase_envelope
                    else "start_infeasible"
                )
                or len(requests) != 1
                or (requests[0]["reason"], requests[0]["token"])
                != ("certified_path_invalidated", log["token"])
            ):
                raise ValueError(
                    "Archived G5 start should yield exactly one named return for its own token"
                )
            rows.append(
                dict(
                    tag=tag,
                    archive_sha256=sha(archive),
                    offer_payload_sha256=hashlib.sha256(
                        offer.data.encode()
                    ).hexdigest(),
                    measured_stamp_ns=log["measured_stamp_ns"],
                    accepted_ns=now,
                    events=events,
                    return_requests=requests,
                    raw_submissions=len(emitted[PLANNED]),
                )
            )
    record = dict(
        scope="Recorded offers and maps replayed through the production owner. Transport and simulated time are in memory. Physical online trials are counted separately.",
        episodes=rows,
    )
    save_json(output, record)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--phase-envelope", type=Path)
    a = p.parse_args()
    for row in replay(a.workspace.resolve(), a.output.resolve(), a.phase_envelope):
        print(row["tag"], row["return_requests"][0]["reason"], row["raw_submissions"])

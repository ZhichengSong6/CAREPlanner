"""Run both F3 native geometric decisions on a recorded F2 physical seed and exact immutable grid."""

import argparse
import os
from pathlib import Path
import re
import shlex
import struct
import subprocess
import tempfile
from zipfile import ZipFile

import numpy as np
from audit_mount_envelope import open_bag
from calibrate_tracking_envelope import MODEL
from compute_fixed_mount_mask import RobotGeometry
from monitor_grid_replay import GRID, states_from_grid
from observation_gain import STUDY, read, sha, write


def build(root, output, source=None):
    checkout = Path(__file__).resolve().parents[2]
    runtime = root / "outputs/r1_unknown_task_lookahead_20261117/baseline/fixed/runtime"
    recipe = (
        runtime
        / "build/egocentric_arm_planner/CMakeFiles/trajectory_execution_manager_node.dir"
    )
    previous = str(runtime).replace(
        "r1_unknown_task_lookahead_", "r1_unknown_task_continuation_"
    )
    variables = dict(
        line.split(" = ", 1)
        for line in (recipe / "flags.make").read_text().splitlines()
        if " = " in line
    )
    flags = [
        v
        for k in ("CXX_DEFINES", "CXX_INCLUDES", "CXX_FLAGS")
        for v in shlex.split(variables[k].replace(previous, str(runtime)))
    ]
    includes = [
        "-I" + str(checkout / "src" / p / "include")
        for p in ("egocentric_arm_planner", "care_confidence_map")
    ]
    obj = output / "native.o"
    src = source or Path(__file__).resolve().with_name("replay_native_stop_proof.cpp")
    binary = output / src.stem
    subprocess.run(
        ["/usr/bin/c++", *includes, *flags, "-O2", "-c", str(src), "-o", str(obj)],
        cwd=recipe.parents[1],
        check=True,
    )
    link = shlex.split(
        (recipe / "link.txt").read_text().replace(previous, str(runtime))
    )
    old = [i for i, s in enumerate(link) if s.endswith(".cpp.o")]
    if len(old) != 1:
        raise ValueError("Unrecognized archived ABI recipe")
    link[old[0]] = str(obj)
    link[link.index("-o") + 1] = str(binary)
    subprocess.run([*link, "-lcrypto"], cwd=recipe.parents[1], check=True)
    return binary, {
        n: sha(p.read_bytes())
        for n, p in {
            "binary": binary,
            "harness_source": src,
            "tracked_recipe": recipe / "link.txt",
            "proof_source": checkout
            / "src/care_confidence_map/include/care_confidence_map/stop_interval_refinement.hpp",
            "vbc_library": runtime / "devel/lib/libtrajectory_risk_evaluator.so",
        }.items()
    }


def result(text):
    tested = []
    final = None
    for line in text.splitlines():
        a = line.split()
        if not a:
            continue
        if a[0] == "test":
            tested.append(
                dict(
                    order=int(a[1]),
                    link=a[2],
                    index=[int(v) for v in a[3:6]],
                    state=int(a[6]),
                    coarse_lower_m=float(a[7]),
                    tested_margin_m=float(a[8]),
                    begin_s=float(a[9]),
                    end_s=float(a[10]),
                    proved=a[11] == "1",
                    slack_m=float(a[12]),
                    cumulative_fk=int(a[13]),
                    f2_contract_margin_m=float(a[14]),
                )
            )
        elif a[0] == "decision":
            if final is not None:
                raise ValueError("Multiple terminal native decisions")
            final = dict(
                all_geometry_clear=a[1] == "1",
                tests=int(a[2]),
                fk=int(a[3]),
                local_replay_wall_s=float(a[4]),
            )
    if not final or final["tests"] != len(tested):
        raise ValueError("Incomplete native replay receipt")
    return dict(final, events=tested)


def brake_parameters(tracker, joints):
    def param(key):
        (value,) = re.findall(
            r"\* /trajectory_execution_manager_node/" + key + r": ([\d.eE+-]+)", tracker
        )
        return float(value)

    return [param("mpc/joint_acceleration_limits/" + j) for j in joints], param(
        "execution/rate"
    )


def inputs(payload, joints, events):
    wantg = {(e["grid_stamp_ns"], e["grid_seq"]) for e in events}
    wantq = {e["joint_stamp_ns"] for e in events}
    grids = {}
    physics = {}
    with open_bag(payload) as bag:
        for topic, m, _ in bag.read_messages(topics=[GRID, "/care_arm/joint_states"]):
            t = m.header.stamp.to_nsec()
            if topic == GRID:
                key = t, m.header.seq
                if key in wantg:
                    g = states_from_grid(m)
                    if key in grids and not np.array_equal(grids[key][0], g):
                        raise ValueError("Conflicting signed grid")
                    grids[key] = (
                        g,
                        [m.height, m.width, m.fields[4].count],
                        struct.unpack_from("<dddd", bytes(m.data)),
                    )
            elif t in wantq:
                order = [m.name.index(j) for j in joints]
                q, v = np.array(m.position)[order], np.array(m.velocity)[order]
                if t in physics and (
                    not np.array_equal(q, physics[t][0])
                    or not np.array_equal(v, physics[t][1])
                ):
                    raise ValueError("Conflicting actual body state")
                physics[t] = q, v
    return grids, physics


def decisions_on_grid(binary, d, model, event, accel, rate, grid, body):
    reaction = (event["decision_ros_ns"] - event["joint_stamp_ns"]) * 1e-9 + 1 / rate
    if not np.isclose(reaction, event["reaction_s"], rtol=0, atol=1e-8):
        raise ValueError("Different signed reaction horizon")
    q, v = body
    np.testing.assert_allclose(q, event["used_q"], rtol=0, atol=1e-14)
    np.testing.assert_allclose(v, event["used_dq"], rtol=0, atol=1e-14)
    state, shape, origin = grid
    env = dict(
        os.environ,
        CARE_BRAKING_RESPONSE_FILE=str(d / "f3/braking_response.json"),
        CARE_SPEED_ENVELOPE_FILE=str(d / "f2/tracking_speed_envelope.json"),
        CARE_SPEED_KINEMATIC_URDF=str(model.with_name("Arm.urdf")),
        CARE_TRACKING_ENVELOPE_FILE=str(
            d.parent / "612_round5/e1/tracking_envelope.json"
        ),
    )
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        cwd = Path(tmp)
        (cwd / "state.bin").write_bytes(state.tobytes())
        (cwd / "input.txt").write_text(
            " ".join(map(str, [*shape, *origin, reaction, *q, *v, *accel])) + "\n"
        )
        for design in ("ideal", "response"):
            native = subprocess.run(
                [
                    str(binary),
                    str(model),
                    str(cwd / "input.txt"),
                    str(cwd / "state.bin"),
                    design,
                ],
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            out[design] = result(native.stdout)
    return out


def verify(root, tag, owner, binary, build_receipt, output):
    d = root / STUDY / "612_round6"
    stage = d / "f2"
    rt = stage / "window_inputs" / tag / "baseline/fixed/runtime"
    expanded = read(d / "f3/grid_traces" / (tag + ".json"))
    physical = read(d / "f3/physical_sweeps" / (tag + ".json"))
    (e,) = [
        v["source_event"] for v in expanded["stops"] if v["execution_stamp_ns"] == owner
    ]
    (post,) = [v for v in physical["stops"] if v["owner"] == owner]
    ar = next(rt.glob("*RESULT*.zip"))
    robot = RobotGeometry(rt / MODEL)
    if sha(ar.read_bytes()) != expanded["sources"]["archive_sha256"]:
        raise ValueError("Mismatched native source")
    with ZipFile(ar) as arc:
        tracker = arc.read("logs/low_level_tracker.log").decode(errors="replace")
        payload = arc.read("run/geometry_observations.bag")
    if sha(payload) != physical["bag_sha256"]:
        raise ValueError("Mismatched physical state source")

    a, rate = brake_parameters(tracker, robot.joints)
    grids, physical_inputs = inputs(payload, robot.joints, [e])
    selected = grids[e["grid_stamp_ns"], e["grid_seq"]]
    model = rt / MODEL
    response = d / "f3/braking_response.json"
    speed = d / "f2/tracking_speed_envelope.json"
    calc = decisions_on_grid(
        binary, d, model, e, a, rate, selected, physical_inputs[e["joint_stamp_ns"]]
    )
    state = selected[0]
    first = calc["ideal"]["events"][0]
    if (
        first["link"] != e["link"]
        or abs(first["coarse_lower_m"] - e["native_distance_lower_m"]) > 1e-7
        or abs(first["f2_contract_margin_m"] - e["native_margin_m"]) > 1e-7
        or abs(first["begin_s"] - e["native_stop_t_s"]) > 1e-6
    ):
        raise ValueError("Native replay did not reproduce the original signed decision")
    record = dict(
        tag=tag,
        execution_stamp_ns=owner,
        native_stop=e,
        all_cells=len(state),
        state_grid_sha256=sha(state.tobytes()),
        archive_sha256=expanded["sources"]["archive_sha256"],
        bag_sha256=sha(payload),
        build_sha256=build_receipt,
        speed_artifact_sha256=sha(speed.read_bytes()),
        braking_response_sha256=sha(response.read_bytes()),
        urdf_sha256=sha(model.read_bytes()),
        ideal_projection=calc["ideal"],
        response_aware_projection=calc["response"],
        measured=dict(
            samples=post["actual_samples"],
            occupied_deployed_unknown_frames=post["measured_unknown_certain_inside"],
            same_owner_finish=post["end_reason"],
            last_stamp_ns=post["end_ns"],
            cited_target=post.get("cited_target_actual"),
            minimum_margin_interval_m=post[
                "measured_full_body_to_UNKNOWN_minus_deployed_margin_interval_m"
            ],
        ),
        clock_scope="The original grid, native pose, speed and FK limits are fixed. Wall time is measured locally. Counterfactuals omit concurrent input updates, historical scheduling and the actual physical response to withholding a stop.",
    )
    write(output / (tag + "_" + str(owner) + ".json"), record)
    return record


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--owner", type=int, required=True)
    a = p.parse_args()
    if os.getenv("CARE_STOP_CAUSE_AUDIT") != "true":
        p.error("Set CARE_STOP_CAUSE_AUDIT=true for offline analysis")
    import sys

    root = a.workspace.resolve()
    sys.path.insert(
        0,
        str(
            root
            / "outputs/r1_unknown_task_lookahead_20261117/baseline/fixed/runtime/src/egocentric_arm_planner/scripts"
        ),
    )
    with tempfile.TemporaryDirectory() as temp:
        binary, h = build(root, Path(temp))
        x = verify(root, a.tag, a.owner, binary, h, a.output)
        print(
            x["tag"],
            x["execution_stamp_ns"],
            x["ideal_projection"],
            x["response_aware_projection"],
            flush=True,
        )

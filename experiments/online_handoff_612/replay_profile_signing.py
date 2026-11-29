"""Submit certified segments to native final GCDF and exact VBC on a frozen archive map."""

import argparse
import contextlib
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
from slow_motion_attribution import STUDY, archive_case, read
from audit_mount_envelope import open_bag, replay
from compute_fixed_mount_mask import RobotGeometry
from observation_native_replay import OfflineGates
from unknown_distance_tracking import PRIOR_TOPIC, RAY_TOPIC
from monitor_grid_replay import GRID, states_from_grid
from calibrate_tracking_envelope import save_json


def frozen_input(archive, stamp, prior):
    last = np.full(len(prior), -np.inf)
    initial = None
    native = None
    with ZipFile(archive) as z, open_bag(z.read("run/geometry_observations.bag")) as b:
        for topic, msg, received in b.read_messages(
            topics=[GRID, PRIOR_TOPIC, RAY_TOPIC]
        ):
            if native is not None and received.to_nsec() > stamp + 100000000:
                break
            if topic == GRID:
                if msg.header.stamp.to_nsec() == stamp:
                    native = msg
                continue
            if max(msg.header.stamp.to_nsec(), received.to_nsec()) > stamp:
                continue
            if topic == PRIOR_TOPIC:
                data = replay.array(msg)
                ids = replay.indices(np.stack([data[key] for key in "xyz"], axis=-1))
                initial = np.zeros(len(prior))
                initial[ids] = data["confidence"]
            else:
                free, hits = replay.integrate(replay.array(msg))
                last[np.r_[np.flatnonzero(free), hits]] = (
                    max(msg.header.stamp.to_nsec(), received.to_nsec()) * 1e-9
                )
    if native is None or initial is None:
        raise ValueError("Missing initial evidence or frozen map")
    state = states_from_grid(native)
    age = stamp * 1e-9 - last
    # Cells already known when the acquisition starts have an archived confidence
    # but no individual last-ray time. Use the beginning of simulation as a
    # conservative age; refuse a confidence threshold mismatch anywhere.
    initial_only = (initial > 0.5) & (prior == 0) & ~np.isfinite(last)
    age[initial_only] = stamp * 1e-9
    conf = np.maximum(prior, np.exp(-age / 100.0))
    if np.any((state != 2) & ((conf > 0.5) != (state == 1))):
        raise ValueError(
            "Source rays, prior and frozen binary map disagree: "
            + str(np.flatnonzero((state != 2) & ((conf > 0.5) != (state == 1)))[:30])
        )
    return native, state, (prior, age, conf)


def main(root, store, tag, profiles, model, selector, repeats, limit):
    checkout = Path(__file__).resolve().parents[2]
    sys.path[:0] = [
        str(checkout / "src/egocentric_arm_planner/scripts"),
        str(checkout / "src/care_visibility_cdf/scripts"),
        str(checkout / "scripts"),
    ]
    base = root / STUDY
    case, archive, _ = archive_case(root, tag)
    rt = case / "baseline/fixed/runtime"
    source = read(case / "baseline/runs" / (tag + ".json"))["actual_environment"]
    frozen = {
        int(target): read(profiles / (tag + "_" + str(target) + ".json"))
        for target in (20623, 16937)
    }
    record = frozen[20623]
    stamp = record["map_ns"]
    prior = np.load(base / "612_round8/h4/source_height_clutter.npz")["prior"].astype(
        float
    )
    cloud, state, evidence = frozen_input(archive, stamp, prior)
    if hashlib.sha256(state.tobytes()).hexdigest() != record["map_sha256"]:
        raise ValueError("Stored profile map differs")
    urdf = rt / "src/arm_description/urdf/Arm_with_self_filter_collision.urdf"
    scene = SimpleNamespace(
        runtime=rt,
        row=dict(tag=tag, at_ns=stamp),
        archive=archive,
        grid_sha=record["map_sha256"],
        grid=np.choose(state, [1, 0, 2]),
        q0=np.asarray(record["vertices"][0]),
        dq=np.zeros(7),
        body=RobotGeometry(urdf),
    )
    env = dict(
        CARE_TRACKING_SAFETY_MARGIN="true",
        CARE_UNIFIED_MARGIN="true",
        CARE_PHASE_ENVELOPE="false",
        CARE_SPEED_CAP_FROM_ENVELOPE="true",
        CARE_REPLAN_LADDER="true",
        CARE_UNKNOWN_HARD_FLOOR_M="0.005",
        CARE_BRAKE_START_ENVELOPE_FILE=str(model),
        CARE_TRACKING_ENVELOPE_FILE=str(base / "612_round5/e1/tracking_envelope.json"),
    )
    store.mkdir(parents=True, exist_ok=True)
    from certified_path_runtime import message
    from certified_path_contract import trajectory_digest

    records = []
    receipts = store / "signing.jsonl"
    with contextlib.ExitStack() as stack:
        tmp = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="c619v_")))

        def logs():
            import shutil

            for path in tmp.glob("*.log"):
                shutil.copyfile(path, store / path.name)

        stack.callback(logs)
        gates = OfflineGates(
            scene,
            root,
            store,
            tmp,
            stack,
            source_environment=source,
            frozen_evidence=evidence,
            tracking_grid=cloud,
            selector=selector,
            overrides=env,
        )
        with receipts.open("w", buffering=1) as out:
            for rep in range(repeats):
                for target, record in frozen.items():
                    for p in record["segments"][: limit or None]:
                        curve = tuple(np.asarray(x) for x in zip(*p["points"]))
                        row = dict(
                            tag=tag,
                            target=target,
                            repetition=rep + 1,
                            segment=p["index"],
                            curve_sha256=trajectory_digest(message(p["points"], stamp)),
                            path_id=record["path_id"],
                            map_sha256=record["map_sha256"],
                            candidate_certified=True,
                            approved=False,
                        )
                        try:
                            raw = gates.evaluate(curve)
                            vbc = raw["vbc"]
                            if (
                                vbc.get("unified_envelope_sha256")
                                != record["envelope_sha256"]
                            ):
                                raise ValueError(
                                    "Native VBC envelope identity mismatch: "
                                    + repr(vbc)
                                )
                            row.update(
                                final_gcdf=raw["final_gcdf_pass"],
                                wrist_clear=len(raw["wrist_occupied_cells"]) == 0,
                                native_vbc=vbc,
                                stamp=raw["stamp"],
                                approved=bool(
                                    raw["passed"] and vbc["unified_check"] == "pass"
                                ),
                            )
                        except (ValueError, RuntimeError) as exc:
                            row["missing_or_invalid_receipt"] = str(exc)
                        out.write(json.dumps(row, sort_keys=True) + "\n")
                        records.append(row["approved"])
                    print(
                        tag,
                        rep + 1,
                        target,
                        "approved",
                        sum(records),
                        "of",
                        len(records),
                        flush=True,
                    )
    save_json(
        store / "summary.json",
        dict(
            segments=len(records),
            passed=sum(records),
            frozen_map_sha256=scene.grid_sha,
            envelope_sha256=record["envelope_sha256"],
            source_archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
            evidence="Frozen raw rays, native grid, measured starting q and nominal path q/dq at later handoffs",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("workspace", "output", "profiles", "model", "selector"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--repeats", type=int, default=6)
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    main(
        a.workspace.resolve(),
        a.output.resolve(),
        a.tag,
        a.profiles.resolve(),
        a.model.resolve(),
        a.selector.resolve(),
        a.repeats,
        a.limit,
    )

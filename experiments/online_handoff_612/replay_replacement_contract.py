"""Replay the recorded per-head R1 returns from the 24 case014 benchmark windows."""
import argparse
from collections import Counter
from functools import lru_cache
import csv
import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[2] / "src/care_visibility_cdf/scripts"
sys.path.insert(0, str(SCRIPTS))
from proposal_contract import classify_proposal


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def clock_window(mark, win):
    return (win["start_monotonic_s"] <= mark["monotonic_s"] <= win["end_monotonic_s"]
            and win["start_ros_s"] <= mark["ros_s"] <= win["end_ros_s"])


def proved_source(workspace, deployment, relative):
    selected = [entry for entry in deployment["files"] if entry["path"].endswith(relative)]
    if len(selected) != 1:
        raise ValueError("Ambiguous deployed source " + relative)
    path = workspace / selected[0]["path"]
    if digest(path) != selected[0]["sha256"]:
        raise ValueError("Deployed source SHA does not match " + relative)
    return path, selected[0]["sha256"]


def replay(workspace, roots, out):
    from urdf_parser_py.urdf import URDF
    from validate_visibility_oracle import DEFAULT_JOINT_NAMES, DEFAULT_SENSOR_FRAMES, find_chain_joints, fk_transform, sensor_margin

    @lru_cache(None)
    def sensor_chains(path):
        model = URDF.from_xml_file(str(path))
        return [find_chain_joints(model,"base_link",head) for head in DEFAULT_SENSOR_FRAMES]

    rows, inputs = [], []
    tags = [f"c612{group}{scene}{repeat}" for group in "btad" for scene in ("clutter","empty") for repeat in (1,2,3)]
    for tag in tags:
        location = roots / tag
        receipt = json.loads((location / "baseline/runs" / (tag + ".json")).read_text())
        win = receipt["result"]["benchmark_window"]
        deployment = json.loads((location / "deployment.json").read_text())
        rolling, h_rolling = proved_source(workspace, deployment, "/src/care_visibility_cdf/scripts/vbc_deadline_waypoint_rolling_impl.py")
        model_source, h_model = proved_source(workspace, deployment, "/src/care_visibility_cdf/scripts/per_sensor_visibility_runtime.py")
        urdf, h_robot = proved_source(workspace,deployment,"/src/arm_description/urdf/Arm.urdf")
        control = rolling.read_text()
        if "return dict(q_vis=best['q']" not in control or "per_sensor_selected_sensor_id=sid" not in control:
            raise ValueError("The selected head cannot reconstruct the archived top-level return")
        model_text = model_source.read_text()
        if not all(text in control for text in (
            "frame = runtime.sensor_chains[sid][-1].child", "mask = runtime.sensor_masks[sid]",
            "per_sensor_selected_rank=int(list(order).index(sid))+1", "q_zero=measured.tolist()",
            "measured.shape != (7,) or not np.isfinite(measured).all()"
        )) or not all(text in model_text for text in (
            "for frame in DEFAULT_SENSOR_FRAMES", "masks[s, joint_index[name]] = 1.0",
            "self.sensor_masks = torch.tensor(", "order = torch.argsort("
        )):
            raise ValueError("The archived directional metadata producer has changed")
        chains = sensor_chains(urdf.resolve())
        runtime = location / "baseline/fixed/runtime"
        trace = runtime / "outputs/cdf_model_ab" / (tag + "_observation.jsonl")
        with trace.open() as stream:
            directions = [e for e in map(json.loads,stream) if e["stage"] == "local_r1_observation_direction"]
        archive = next(runtime.glob("*RESULT*zip"))
        if digest(archive) != receipt["result"]["archive_sha256"]:
            raise ValueError("Archive SHA mismatch: "+tag)
        with ZipFile(archive) as z:
            member = "run/projector_traces/candidate_replacement.jsonl"
            returns = list(map(json.loads,z.open(member))) if member in z.namelist() else []
        before = len(rows)
        for e in returns:
            if not clock_window(e,win) or "hybrid" not in e:
                continue
            h, points = e["hybrid"], e["points"]
            sid = h.get("selected_sensor_id")
            matches = [x for x in directions if x["fields"]["sensor"] == sid and
                x["fields"]["compute_ms"] == h["compute_ms"] and x["fields"]["points"] == points and
                x["fields"]["stage_ms"] == h["stage_ms"] and
                e["generation_started_wall"] <= x["monotonic_s"] <= e["monotonic_s"]]
            if len(matches)!=1:
                raise ValueError(f"{tag} {e['request_id']}: generating event did not match uniquely")
            candidates = h["candidates"]
            choice = [row for row in candidates if row["sensor_id"] == sid]
            if len(choice)!=1 or max(candidates,key=lambda r:2*r["target_margin_m"]-r["start_margin_m"])!=choice[0]:
                raise ValueError("Cannot reconstruct selected direction from the producer contract")
            selected = choice[0]
            chain = chains[sid]
            frame = chain[-1].child
            joint_names = {j.name for j in chain}
            mask = [float(name in joint_names) for name in DEFAULT_JOINT_NAMES]
            raw = dict(per_sensor_hybrid=h,q_vis=selected["q"],per_sensor_selected_sensor_id=sid)
            kind,q,sensor,why = classify_proposal(raw)
            geom = None
            if kind == "local_r1_direction":
                pose = fk_transform(chains[sensor], dict(zip(DEFAULT_JOINT_NAMES,q)))
                # The deployed PyTorch producer first converted coordinates to its float32 tensor.
                conservative = [sensor_margin(p,pose,50.,66.,.20,.70)[0]-.01
                                for p in np.asarray(points,dtype=np.float32).astype(float)]
                if abs(min(conservative) - selected["target_margin_m"]) > 2e-7:
                    raise ValueError(f"{tag} {e['request_id']}: recorded G differs from independent URDF replay")
                if max(conservative) < -.02:
                    geom = "geometry_rejected:conservative_fov"
                elif min(conservative) < -.02:
                    geom = "geometry_rejected:conservative_fov_on_recorded_set"
                else:
                    geom = "needs_live_geometry"
            rows.append(dict(tag=tag,request_id=e["request_id"],query_stamp_ns=int(e["grant"]["query_stamp_ns"]),
                mode_epoch=int(e["grant"]["mode_epoch"]),selected_sensor=sid,selected_q=q,
                event=e["event"],ros_s=e["ros_s"],model_trace_sequence=matches[0]["sequence"],
                model_trace_mono_s=matches[0]["monotonic_s"],grant=e["grant"],points=points,
                return_hybrid=h,measured_seed=e["measured_seed"],selected_kind=kind,
                reconstructed_sensor_frame=frame,reconstructed_joint_mask=mask,
                recovered_top_level_rank=None,recovered_q_zero=None,
                contract_error_field=why or None,frozen_start_g=selected["start_margin_m"],
                frozen_target_g=selected["target_margin_m"],per_point_geometric_g_m=conservative if geom else None,
                joint_candidate_built=kind=="local_r1_direction",geometry_replay=geom,
                actual_geometry_passed=False,actual_signed_commit=False,actual_blocked_region_echo=False))
        inputs.append(dict(tag=tag,archive_sha256=receipt["result"]["archive_sha256"],
            producer_sha256=h_rolling,geometry_sha256=h_model,urdf_sha256=h_robot,records=len(rows)-before))
    if len(rows)!=153:
        raise ValueError(f"Expected 153 recorded in-window uses, found {len(rows)}")
    report=dict(semantics=dict(q_vis="Unique selected candidate.q, verified against archived generator source and an independent observation event",
        selected_sensor="Inner selected id verified by independent producer trace. Outer id mirrors both in the deployed code.",
        metadata="The original terminal retained hybrid, replacement seed and points. The selected frame and seven-element upstream-joint mask are uniquely reconstructed from the deployed URDF and producer. The rank is index+1 in the eight-head ranking and q_zero is the seven finite activation-state joint positions after clamping. Their exact historical values are unavailable. The separate replacement seed is not substituted for q_zero.",
        geometry="Recomputed conservative G for every original point, independent of the old no_geometric_candidate. The deployed replacement floor is constrained to [-0.02,0] m.",
        motion="Historical returns produced no new token. Offline geometric replay cannot create a historical safe commit or ToF echo."),
        counts=dict(returns=len(rows),kinds=dict(Counter(r["selected_kind"] for r in rows)),
            frozen_geometry=dict(Counter(r["geometry_replay"] for r in rows)),
            actual_committed=0,actual_blocked_region_echo=0),
        inputs=inputs,returns=rows)
    out.mkdir(parents=True, exist_ok=True)
    (out/"c2_replacement_returns.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    with (out/"c2_replacement_returns.csv").open("w",newline="") as f:
        keys=("tag","request_id","mode_epoch","query_stamp_ns","ros_s","selected_sensor","selected_kind","reconstructed_sensor_frame","reconstructed_joint_mask","frozen_start_g","frozen_target_g","joint_candidate_built","geometry_replay","actual_signed_commit","actual_blocked_region_echo","model_trace_sequence")
        writer=csv.DictWriter(f,fieldnames=keys,extrasaction="ignore");writer.writeheader();writer.writerows(rows)
    print(json.dumps(report["counts"]))
    return report


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workspace",type=Path,required=True);ap.add_argument("--inputs",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    args=ap.parse_args();replay(args.workspace.resolve(),args.inputs.resolve(),args.output.resolve())

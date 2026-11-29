"""Compare actual stops with the full UNKNOWN grid at the decision and the measured stop response."""

import argparse
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from actual_f2_stop_sweeps import owner_interval
from brake_start_trials import kinematics
from calibrate_tracking_envelope import MODEL, save_json, sha
from compute_fixed_mount_mask import RobotGeometry
from replay_f3_braking_decision import brake_parameters, inputs
from score_hard_floor import HARD_FLOOR_M, nearest_unknown
from score_tracking_stops import event_window_ns, joined_stop_events
from slow_motion_attribution import archive_case, messages, read


def nominal_stop(geom, links, lever, grid, q, dq, accel, latency, dt=.005):
    stop = np.abs(dq) / accel
    end = latency + max(stop)
    t = np.unique(np.r_[0., latency, latency + stop,
                        np.linspace(0., end, max(1, int(np.ceil(end/dt)))+1)])
    brake = np.minimum(stop, np.maximum(0., t[:, None] - latency))
    curve = q + np.minimum(t, latency)[:, None]*dq + dq*brake - .5*np.sign(dq)*accel*brake**2
    ds, idx = nearest_unknown(geom, links, curve, grid[None, :], np.zeros(len(t), int))
    # Each joint retains its sign under this stopping law. The integral of
    # weighted absolute joint speed on one interval is its weighted excursion.
    # Every material point is within half this upper bound of one endpoint.
    costs = np.abs(np.diff(curve, axis=0)) @ np.array([lever[k] for k in links]).T
    lower = np.minimum(ds[:-1], ds[1:]) - .5*costs if len(t) > 1 else ds
    i, l = np.unravel_index(int(ds.argmin()), ds.shape)
    return dict(lower_m=float(lower.min()), sampled_upper_m=float(ds[i, l]),
                sample_witness=dict(link=links[l], cell=idx[i,l].tolist(), phase_s=float(t[i])),
                samples=len(t), latency_s=latency, max_dt_s=dt)


def stop_verdict(why, lower, upper, measured_min, settled):
    if why != "unknown":
        return "other_safety_reason"
    if upper is not None and upper < HARD_FLOOR_M:
        return "projected_sweep_below_h"
    if measured_min is not None and measured_min < HARD_FLOOR_M:
        return "measured_below_h"
    if lower is not None and lower >= HARD_FLOOR_M and settled and measured_min is not None:
        return "both_full_grid_sweeps_above_h"
    return "unresolved"


def score(root, folder, tag):
    case, path, observation = archive_case(root, tag)
    rec = read(case / "baseline/runs" / (tag + ".json"))
    win = rec["result"]["benchmark_window"]
    side = read(folder / (tag + "_summary.json"))
    if not win["valid"] or side["archive_sha256"] != rec["result"]["archive_sha256"]:
        raise ValueError("Stop response and physical evidence are from different runs")
    phys = folder/(tag+"_physical.npz")
    if side["measured_evidence_sha256"] != sha(phys):
        raise ValueError("Measured frame evidence changed")
    with np.load(phys) as a:
        t, ds = a["t_ns"], a["distances_m"].min(axis=1)
    native = []
    for f in (observation.parent/(tag+"_ros_logs")).glob("*/rosout.log*"):
        if f.parent.name != "latest" and f.is_file():
            with f.open(errors="replace") as stream:
                native.extend(l for l in stream if "[TRACKING_STOP_SWEEP]" in l)
    lo, hi = win["start_ros_ns"], win["end_ros_ns"]
    g = RobotGeometry(case / "baseline/fixed/runtime" / MODEL)
    links, lever = kinematics(g)
    with ZipFile(path) as z:
        log = z.read("logs/low_level_tracker.log").decode(errors="replace")
        events = [s for s in joined_stop_events(log, "".join(native)) if lo <= event_window_ns(s) <= hi]
        tr = [r for _,r in messages(z, "tracker_summary") if "sample_ros_ns" in r]
        geometrical = [s for s in events if s["reason"] in ("unknown","occupied")
                       and s.get("grid_stamp_ns") and s.get("joint_stamp_ns")]
        grids, states = inputs(z.read("run/geometry_observations.bag"), g.joints, geometrical) if geometrical else ({}, {})
    starts = read(folder/(tag+"_start_motion.json"))["owners"]
    ordered = sorted((r["received_ns"],r["execution_stamp_ns"]) for r in starts)
    acceleration, rate = brake_parameters(log, g.joints) if geometrical else (None,None)
    result = []
    for s in events:
        owner, at = s["execution_stamp_ns"], event_window_ns(s)
        settled = min((int(r["sample_ros_ns"]) for r in tr if r.get("execution_state") == "STOPPED_HOLD"
                       and int(r.get("execution_stamp_ns",0))==owner and int(r["sample_ros_ns"])>=at),default=None)
        next_at = min((tm for tm,j in ordered if tm>at and j!=owner),default=None)
        end, end_reason = owner_interval(at,settled,next_at,hi)
        use = (t>=at) & ((t<end) if end_reason=="replaced" else (t<=end))
        measured = float(ds[use].min()) if np.any(use) else None
        grid = grids.get((s.get("grid_stamp_ns"),s.get("grid_seq")))
        state = states.get(s.get("joint_stamp_ns"))
        curve = None
        if grid is not None and state is not None:
            q, dq = state
            if not np.allclose(q,s["used_q"],atol=2e-15,rtol=2e-15) or not np.allclose(dq,s["used_dq"],atol=2e-15,rtol=2e-15):
                raise ValueError("Decision and latched physical state disagree")
            reaction = (s["decision_ros_ns"]-s["joint_stamp_ns"])*1e-9 + 1/rate
            curve = nominal_stop(g,links,lever,grid[0],q,dq,np.asarray(acceleration),reaction)
        verdict = stop_verdict(s["reason"], curve["lower_m"] if curve else None,
                               curve["sampled_upper_m"] if curve else None,measured,end_reason=="settled")
        result.append(dict(native=s, nominal=curve, whole_body_measured_min_m=measured,
                           measured_frames=int(np.sum(use)), end_ns=end, end_reason=end_reason, classification=verdict))
    counts = dict(Counter(r["classification"] for r in result))
    out = dict(tag=tag,archive_sha256=rec["result"]["archive_sha256"],hard_floor_m=HARD_FLOOR_M,
               events=result,counts=counts,
               operational_false_stops=counts.get("both_full_grid_sweeps_above_h",0),
               unresolved=counts.get("unresolved",0),
               interpretation="Both the independently computed nominal full-grid stopping sweep and the actual "
                    "measured full-grid sweep through the signed owner's settled receipt stay above h. "
                    "A safety stop changes what the arm does; unbraked counterfactual motion was not observed.")
    save_json(folder/(tag+"_floor_stops.json"),out)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("tags",nargs="+")
    a=p.parse_args()
    for tag in a.tags:
        r=score(a.workspace,a.output,tag)
        print(tag,r["counts"],flush=True)

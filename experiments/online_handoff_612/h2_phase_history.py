"""Empirical start latency, settlement and conditional support in the original G1 trials."""
import argparse
import csv
from pathlib import Path

import numpy as np
from brake_start_envelope import PHYSICS, geometry
from brake_start_trials import MODEL, STUDY, read
from calibrate_tracking_envelope import displacements, save_json


def series(root, co, path):
    rec = read(path)
    with np.load(path.with_suffix(".npz")) as data:
        ref = data["ref"]
        limited = data["limited"]
    t = ref[:,0].astype("int64")
    # Keep the last real published reference at an identical control timestamp.
    unique = np.r_[np.flatnonzero(np.diff(t) > 0), len(t)-1]
    ref, t = ref[unique], t[unique]
    physical = co / "sessions" / rec["session"] / "physics.bin"
    physics = np.memmap(physical, dtype=PHYSICS, mode="r",
                        shape=(physical.stat().st_size // PHYSICS.itemsize,))
    pt = physics["ns"]
    before = pt.searchsorted(rec["begin_ros_ns"])
    after = pt.searchsorted(int(t[-1]), "right")
    pp = physics[before:after]
    if not len(pp) or np.any(np.diff(pp["ns"]) != 1_000_000):
        raise ValueError(f"No continuous physics source: {path}")
    rt = t[(t >= rec["begin_ros_ns"]) & (t <= pp["ns"][-1])]
    ref = ref[t.searchsorted(rt)]
    return rec, rt, ref, limited, pp


def history(root, work, out):
    training = root / STUDY / "612_round7/g1"
    geom, points = geometry(work / MODEL)
    g1 = read(training / "v3_age50_brake_start.json")
    links = list(g1["links"])
    rows, holds = [], []
    for cname in ("main", "external", "domain_train", "domain_validation"):
        co = training / cname
        for p in sorted((co / "trials").glob("*.json")):
            r, rt, ref, limited, phy = series(root, co, p)
            start, trig, settle = (r[k] for k in ("begin_ros_ns","trigger_ros_ns","settled_native_ros_ns"))
            # Same native measured-rest threshold as ExecutionStopState (.001 rad/s).
            moving = np.abs(phy["v"]).max(axis=1) > .001
            first = np.flatnonzero(moving & (phy["ns"] < trig))
            stop = np.flatnonzero(moving & (phy["ns"] >= trig) & (phy["ns"] <= settle))
            qzero = np.flatnonzero((limited[:,0] >= trig) & (np.abs(limited[:,1:8]).max(axis=1)<=1e-9))
            physical_stop = int(phy["ns"][stop[-1]] + 1_000_000) if len(stop) else trig
            tail = np.flatnonzero(rt >= settle)
            if not len(tail):
                raise ValueError("Native held reference missing")
            # Forced-stop references may follow the measured pose. This is
            # descriptive; it may not be credited as a planned endpoint.
            qlive = phy["q"][phy["ns"].searchsorted(rt[tail])]
            qs = geom.poses(links, np.vstack((ref[tail,1:8], qlive)))
            measured = [float(displacements(qs[l][:len(tail)],qs[l][len(tail):],points[l])[1].max())
                        for l in links]
            holds.append(measured)
            rows.append(dict(
                cohort=cname, index=r["index"], kind=r["kind"], original_split=r["split"],
                token=r["execution_stamp_ns"], begin_ns=start, trigger_ns=trig,
                first_physical_movement_ns=int(phy["ns"][first[0]]) if len(first) else None,
                first_start_response_s=float((phy["ns"][first[0]]-start)*1e-9) if len(first) else None,
                first_zero_limiter_ns=int(limited[qzero[0],0]) if len(qzero) else None,
                last_physical_motion_to_native_rest_s=(settle-physical_stop)*1e-9,
                native_settled_ns=settle, last_recorded_reference_ns=int(rt[-1]),
                terminal_observation_s=(rt[-1]-settle)*1e-9,
                max_reference_drift_after_native_settle_rad=float(np.ptp(ref[tail,1:8],axis=0).max()),
                **{l+"_held_e_m":v for l,v in zip(links,measured)}))
    result = dict(
        sources="All retained G1 trials, real 1 ms ODE states, tracker references and limiter output.",
        distinct_trials=len(rows), physical_start_responses=sum(v["first_start_response_s"] is not None for v in rows),
        max_first_start_response_s=max(v["first_start_response_s"] for v in rows if v["first_start_response_s"] is not None),
        max_stationarity_confirmation_after_last_movement_s=max(v["last_physical_motion_to_native_rest_s"] for v in rows),
        terminal_observation_range_s=[float(x) for x in np.percentile([v["terminal_observation_s"] for v in rows],[0,100])],
        observed_fixed_reference_post_emergency_max_e_m=dict(zip(links,np.max(holds,axis=0).tolist())),
        h_plus_1p2e_post_emergency_m=dict(zip(links,(.005+1.2*np.max(holds,axis=0)).tolist())),
        planned_endpoint_trials=0, endpoint_hold_table_qualified=False,
        g1_link_caps_mps={l:g1["links"][l]["max_calibrated_speed_mps"] for l in links})
    out.mkdir(parents=True,exist_ok=True)
    with (out/"g1_phase_measurements.csv").open("w") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    save_json(out/"g1_phase_history.json",result)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace",type=Path,required=True)
    args=parser.parse_args();r=args.workspace.resolve()
    print(history(r,Path(__file__).resolve().parents[2],r/STUDY/"612_round8/h2"))

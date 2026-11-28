"""Independently reconstruct bounded D3 routes and tabulate every retained visible viewpoint."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from observation_feasibility import read, save, sha
from observation_native_replay import curves, measured_brake


def verify_curve(folder, curve, digest, expected_map):
    data = np.array(np.column_stack(curve), dtype="<f8", order="C")
    if hashlib.sha256(data.tobytes()).hexdigest() != digest:
        raise ValueError("Curve is different from the archived input")
    receipt = read(folder / "receipts" / (digest + ".json"))
    r, scope = receipt["result"], receipt["scope"]
    if scope["map_sha256"] != expected_map or receipt["curve_sha256"] != digest:
        raise ValueError("Curve belongs to another map")
    vb = r["vbc"]
    if (
        not vb["success"]
        or vb["stamp"] != r["stamp"]
        or vb["sequence"] < 1
        or vb["session"] != "frozen-d3"
        or r["pairs"] <= 0
        or vb["violation"] != bool(vb["n"])
        or not np.allclose(r["q0"], curve[1][0], rtol=0, atol=1e-13)
        or not np.allclose(r["q1"], curve[1][-1], rtol=0, atol=1e-13)
    ):
        raise ValueError("Incomplete pair of independent native receipts")
    passed = (
        r["final_gcdf_pass"] and not r["wrist_occupied_cells"] and not vb["violation"]
    )
    if passed != r["passed"]:
        raise ValueError("Inconsistent gate decision")
    return r


def write_csv(file, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with file.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def table_row(target, decision, method, n, digest, r):
    vbc = r["vbc"]
    witness = (vbc["leading_witness"] or [{}])[0]
    return dict(
        target=target,
        pose_ids=json.dumps(decision["pose_ids"]),
        method=method,
        segment=n,
        curve_sha256=digest,
        replay_stamp_ns=r["stamp"],
        replay_sequence=vbc["sequence"],
        passed=r["passed"],
        final_gcdf_pass=r["final_gcdf_pass"],
        final_gcdf_pairs=r["pairs"],
        wrist_occupied_cells=len(r["wrist_occupied_cells"]),
        vbc_violation=vbc["violation"],
        vbc_count=vbc["n"],
        vbc_reason=vbc["reason"],
        first_vbc_link=witness.get("sweeping_link"),
        first_vbc_primitive=witness.get("source_collision_name"),
        first_vbc_xyz=json.dumps(witness.get("point")),
    )


def collect(dest):
    endpoint_rows, curve_rows, targets = [], [], []
    for target in (1, 2, 3):
        folder = dest / "endpoint_audits" / str(target)
        result = read(folder / "endpoints.json")
        source = dest / ("dossier_%d.json" % target)
        if sha(source) != result["dossier_sha256"]:
            raise ValueError("Viewpoint catalog changed")
        catalog = read(source)
        visible = {
            p["pose_id"]: p
            for p in catalog["representatives"]
            if p["fast_body_filter"] and p["clear_positive_heads"]
        }
        assigned = [i for x in result["decisions"] for i in x["pose_ids"]]
        if set(assigned) != set(visible) or len(set(assigned)) != len(assigned):
            raise ValueError("Missing or duplicated retained viewpoint")
        if not assigned:
            targets.append(
                dict(
                    target=target,
                    catalog_rows=0,
                    distinct_10_decimal=0,
                    audited_configurations=0,
                    reachable_10_decimal=0,
                    within_six_0p05_rad=0,
                )
            )
            continue
        if not result.get("complete"):
            raise ValueError("Endpoint job incomplete")
        freeze = catalog["freeze"]
        q0, vel = np.asarray(freeze["q_measured"]), np.asarray(freeze["dq_measured"])
        brake = measured_brake(q0, vel)
        expected_map = result["frozen_map_sha256"]
        initial = verify_curve(
            folder, brake, result["initial_brake_curve"], expected_map
        )
        if not initial["passed"]:
            raise ValueError("Initial measured brake failed")
        curve_rows.append(
            table_row(
                target,
                dict(pose_ids=[]),
                "initial_measured_brake",
                0,
                result["initial_brake_curve"],
                initial,
            )
        )
        stop = brake[1][-1]
        group = {}
        for dec in result["decisions"]:
            q = np.asarray(dec["q"])
            zeros = np.zeros((2, len(q)))
            endpoint = verify_curve(
                folder,
                (np.array([0.0, 0.10]), np.stack([q, q]), zeros, zeros),
                dec["endpoint_audit"],
                expected_map,
            )
            if dec["endpoint_certified"] != endpoint["passed"]:
                raise ValueError("Static endpoint receipt differs")
            for i in dec["pose_ids"]:
                if max(abs(np.asarray(visible[i]["q_rad"]) - q)) > 1.01e-10:
                    raise ValueError("Viewpoint merged beyond numerical identity")
            ids = dec["pose_ids"]
            curve_rows.append(
                table_row(
                    target, dec, "endpoint_static", 0, dec["endpoint_audit"], endpoint
                )
            )
            lower = int(np.ceil(max(abs(q - q0)) / 0.05))
            if lower != dec["lower_bound_0p05_rad"]:
                raise ValueError("Joint displacement lower bound differs")
            reasons = []
            successful = []
            for path in dec["attempted_paths"]:
                ix = 0
                failed = False
                current = stop
                schedule = float(brake[0][-1])
                for waypoint in path["waypoints"]:
                    for curve in curves(current, np.asarray(waypoint)):
                        if max(abs(curve[1][-1] - curve[1][0])) > 0.0500000001:
                            raise ValueError("A local step exceeds the 50 mrad limit")
                        digest = path["curves"][ix]
                        r = verify_curve(folder, curve, digest, expected_map)
                        ix += 1
                        curve_rows.append(
                            table_row(target, dec, path["method"], ix, digest, r)
                        )
                        if not r["passed"]:
                            reasons.append(curve_rows[-1])
                            failed = True
                            break
                        schedule += float(curve[0][-1])
                    if failed:
                        break
                    current = np.asarray(waypoint)
                if ix != len(path["curves"]) or path["reached"] == failed:
                    raise ValueError("Unverified suffix or conflicting route decision")
                if path["reached"]:
                    if (
                        max(abs(q - current)) > 1e-10
                        or abs(schedule - path["certified_schedule_s"]) > 1e-7
                    ):
                        raise ValueError("Route did not reach the declared viewpoint")
                    successful.append((ix, schedule, path["method"]))
            if bool(successful) != dec["reached"]:
                raise ValueError("Route witnesses disagree with endpoint decision")
            canonical = tuple(round(float(v), 10) for v in q)
            group[canonical] = group.get(canonical, False) or dec["reached"]
            endpoint_rows.append(
                dict(
                    target=target,
                    pose_ids=json.dumps(ids),
                    q_rad=json.dumps(dec["q"]),
                    heads=json.dumps(dec["heads"]),
                    G_mm=dec["G_mm"],
                    endpoint_certified=endpoint["passed"],
                    path_reached=dec["reached"],
                    lower_bound_joint_steps=lower,
                    tested_routes=len(dec["attempted_paths"]),
                    steps_to_verified_endpoint=successful[0][0] if successful else None,
                    verified_schedule_s=successful[0][1] if successful else None,
                    verified_method=successful[0][2] if successful else None,
                    closest_checked_inf_rad=dec["closest_certified_inf_rad"],
                    closest_checked_q=json.dumps(dec["closest_certified_q"]),
                    failed_path_vbc=sum(x["vbc_violation"] for x in reasons),
                    failed_path_wrist=sum(
                        bool(x["wrist_occupied_cells"]) for x in reasons
                    ),
                    failed_path_gcdf=sum(not x["final_gcdf_pass"] for x in reasons),
                )
            )
        local = [r for r in endpoint_rows if r["target"] == target]
        reached = [r for r in local if r["path_reached"]]
        targets.append(
            dict(
                target=target,
                catalog_rows=len(assigned),
                distinct_10_decimal=len(group),
                audited_configurations=len(local),
                certified_static=sum(r["endpoint_certified"] for r in local),
                reachable_audited=len(reached),
                reachable_10_decimal=sum(group.values()),
                lower_bound_joint_steps_min=min(
                    r["lower_bound_joint_steps"] for r in local
                ),
                lower_bound_joint_steps_max=max(
                    r["lower_bound_joint_steps"] for r in local
                ),
                within_six_0p05_rad=sum(
                    r["lower_bound_joint_steps"] <= 6 for r in local
                ),
                minimum_witnessed_steps=min(
                    (r["steps_to_verified_endpoint"] for r in reached), default=None
                ),
                minimum_witnessed_schedule_s=min(
                    (r["verified_schedule_s"] for r in reached), default=None
                ),
                unique_native_inputs=result["unique_curves"],
            )
        )
    write_csv(dest / "endpoint_audits" / "all_viewpoints.csv", endpoint_rows)
    write_csv(dest / "endpoint_audits" / "all_native_steps.csv", curve_rows)
    save(
        dest / "endpoint_audits" / "summary.json",
        dict(
            targets=targets,
            source="Finite retained complete-cube viewpoints. "
            "Two coordinates near a decimal tie were also audited separately. Reachability within each original catalog group "
            "means at least one inspection-equivalent representative has a complete native path. All non-reaching outcomes are bounded-search results.",
        ),
    )
    return targets


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--d3", required=True, type=Path)
    print(json.dumps(collect(p.parse_args().d3.resolve()), indent=2))

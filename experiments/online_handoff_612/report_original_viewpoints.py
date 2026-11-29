"""Report optical and solid-center implications across every numerically matched E1 reconstruction."""
import argparse
import csv
import json
from pathlib import Path

from evaluate_viewpoint_search import save, sha

def load(path): return json.loads(path.read_bytes())

def limits(values): return [min(values),max(values)]

def summarize(out,backend):
    rows=[];receipts=[]
    for path in sorted((out/"inputs").glob("*.json")):
        meta=load(path);sample=load(out/"cpu"/path.name);r=load(out/backend/path.name)
        if r["input_receipt_sha256"]!=sha(path):
            raise ValueError("Source/input metadata has since changed")
        data=r["rescored"]
        if not data or not all(it["solver_numbers_match"] for it in data):
            raise ValueError("An uncorroborated replay cannot count as a matched original search")
        n=meta["original"]["poses"];vid=limits([e["full_precision_center_audit"]["visible"] for e in data])
        confirmed=limits([e["full_precision_center_audit"]["proven_unknown_inside_exact_solid"] for e in data])
        modes={}
        for name in ["f2_static","zero_unknown"]:
            mode=[e["counts"][name] for e in data];good=limits([x["whole_fov_pairs_passing_proxy"] for x in mode])
            closest=max((v["closest"] for v in mode if v["closest"]),key=lambda k:k["reserve_m"])
            exact=limits([x["exact_clearance_pairs"] for x in mode]);optics=limits([x["finite_source_backed_pairs"] for x in mode])
            modes[name]=dict(visible_and_proxy_signed_clear_pairs=good,visible_and_full_clear_pairs=exact,visible_full_clear_and_real_optical_backing_pairs=optics,
                number_proxy_clear_rows=limits([x["proxy_clear_poses"] for x in mode]),closest_primary_safety_witness=closest,
                best_minimum_proxy_reserve_m=limits([x["closest"]["reserve_m"] for x in mode]))
        least_penetration=max((e["full_precision_center_audit"]["closest_escape"] for e in data),key=lambda r:r["signed_distance_m"])
        rows.append(dict(tag=r["tag"],token=r["token"],map_ros_ns=meta["map_stamp_ns"],original_pose_rows=n,
                 original_whole_fov_pairs=meta["original"]["whole_fov_pairs"],original_proxy_clear_poses=meta["original"]["proxy_clear_poses"],
                 original_joint_passed=meta["original"]["proxy_clear_pairs"],source_combinations_tested=len(sample["hypotheses"]),
                 matching_original_counters=len(data),reconstructed_different_q_arrays=len({x["float32_q_sha256"] for x in data}),
                 visible_pose_rows_min=vid[0],visible_pose_rows_max=vid[1],exact_proven_unknown_penetration_min=confirmed[0],
                 exact_proven_unknown_penetration_max=confirmed[1],
                 f2_proxy_intersection_max=modes["f2_static"]["visible_and_proxy_signed_clear_pairs"][1],
                 zero_unknown_intersection_max=modes["zero_unknown"]["visible_and_proxy_signed_clear_pairs"][1],
                 f2_closest_reserve_mm=1000*modes["f2_static"]["closest_primary_safety_witness"]["reserve_m"],
                 f2_closest_link=modes["f2_static"]["closest_primary_safety_witness"]["link"],
                 f2_closest_center=json.dumps(modes["f2_static"]["closest_primary_safety_witness"]["center_index"]),
                 zero_closest_reserve_mm=1000*modes["zero_unknown"]["closest_primary_safety_witness"]["reserve_m"],
                 zero_closest_link=modes["zero_unknown"]["closest_primary_safety_witness"]["link"],
                 zero_closest_center=json.dumps(modes["zero_unknown"]["closest_primary_safety_witness"]["center_index"]),
                 least_confirmed_unknown_penetration_mm=-1000*least_penetration["signed_distance_m"],
                 native_witness_link=least_penetration["link"],native_witness_center=json.dumps(least_penetration["center_index"])))
        receipts.append(dict(token=r["token"],tag=r["tag"],map_ros_ns=meta["map_stamp_ns"],archive_sha256=meta["source_archive_sha256"],
             pose_id_scheme="zero based, per request, Sobol batch index plus row",q_and_grid_never_saved_in_original_IPC=True,
             start_order=meta["worker_start_order"],old_as_run_unknown_floor_m=meta["e1_worker_unknown_floor_m"],
             native_unknown_floor_m=meta["f2_configured_unknown_floor_m"],input_sha256=sha(path),
             rerun_receipt_sha256=sha(out/backend/path.name),original_reply=meta["original"],center_evidence=meta["grid_source_bounds"],
             worst_certified_unknown_center_in_least_penetrating_visible_pose=least_penetration,modes=modes))
    if len(rows)!=6 or [sum(row[k] for row in rows) for k in ("original_pose_rows","original_whole_fov_pairs","original_proxy_clear_poses","original_joint_passed")]!=[36864,14600,1898,0]:
        raise ValueError("Lost or duplicated an original directed E4 request")
    with (out/(backend+"_per_request.csv")).open("w") as stream:
        wr=csv.DictWriter(stream,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
    totals={k:sum(r[k] for r in rows) for k in ["original_pose_rows","original_whole_fov_pairs","original_proxy_clear_poses",
            "original_joint_passed","source_combinations_tested","matching_original_counters","visible_pose_rows_min","visible_pose_rows_max",
            "exact_proven_unknown_penetration_min","exact_proven_unknown_penetration_max","f2_proxy_intersection_max","zero_unknown_intersection_max"]}
    summary=dict(method=backend,totals=totals,per_request=receipts,
        closest_f2_witness=max([r["modes"]["f2_static"]["closest_primary_safety_witness"] for r in receipts],key=lambda x:x["reserve_m"]),
        closest_zero_witness=max([r["modes"]["zero_unknown"]["closest_primary_safety_witness"] for r in receipts],key=lambda x:x["reserve_m"]),
        least_proven_penetration=max([r["worst_certified_unknown_center_in_least_penetrating_visible_pose"] for r in receipts],key=lambda x:x["signed_distance_m"]),
        scope="Original GPU integer counts and extrema corroborate E1-conditioned reconstructions. The original IPC carried measured q and grid bytes that were not retained. Multiple admissible reconstructions are kept, with source/archive hashes and exact retained statistics. Data exclude no untested posture outside the original samples. UNKNOWN-center penetration is evaluated with independent float64 URDF FK and analytic solid SDF at centers known to be forbidden from original source bounds. FOV uses original whole-closed-cell threshold. The zero-UNKNOWN comparison retains each link's occupied floor.")
    save(out/(backend+"_summary.json"),summary)
    return summary

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--folder",type=Path,required=True)
    p.add_argument("--backend",choices=("cpu_verified","cuda"),required=True)
    a=p.parse_args();print(summarize(a.folder,a.backend)["totals"])

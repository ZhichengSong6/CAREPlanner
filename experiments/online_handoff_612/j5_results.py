"""Summarize the preregistered J5 comparisons with independent GCDF and dynamics gates."""
import argparse
from pathlib import Path
from brake_start_trials import read
from calibrate_tracking_envelope import sha,save_json


def summary(folder):
    obs=read(folder/"j2_height_clutter.json");routes=obs["selected_routes"]
    duration=lambda row,model:row["estimates"][model]["native_waypoint_motion_s"]
    modes=("empirical","50","80")
    comparisons={r["id"]:{k:duration(r,k) for k in modes} for r in routes}
    totals={k:sum(duration(r,k) for r in routes) for k in modes}
    reduction={k:1-totals[k]/totals["empirical"] for k in modes[1:]}
    each={r["id"]:{k:1-duration(r,k)/duration(r,"empirical") for k in modes[1:]} for r in routes}
    b1={}
    for scene in ("height_clutter","baseline"):
        src=folder/("B1_"+scene+".json");rs=read(src)["selected_routes"]
        best={}
        for k in modes:
            finite=[(duration(r,k),r["id"]) for r in rs if duration(r,k) is not None]
            numeric=[r["estimates"][k]["continuous_profile_s"] for r in rs if r["estimates"][k]["continuous_profile_s"] is not None]
            best[k]=dict(accepted_by_continuous_geometry=len(finite),
                         fastest_geometry_s=min(finite)[0] if finite else None,fastest_id=min(finite)[1] if finite else None,
                         fastest_numerically_timed_s=min(numeric) if numeric else None)
        evidence=folder.parent/"j3"/scene/"B1/production_gcdf_preview.json";gcdf=read(evidence)
        if gcdf["source_map"]!=read(src)["source"]["map_file_sha256"] or not gcdf["all_paths_excluded_at_shared_start"]:
            raise ValueError("The B1 full-GCDF verdict needs to be recomputed on this map")
        b1[scene]=dict(routes=len(rs),comparisons=best,geometry_source_sha256=sha(src),
            full_planner_times_s={k:None for k in modes},common_start_gcdf_configuration_distance=gcdf["start"].get("learned_score",gcdf["start"].get("distance_m")),required_gcdf_configuration_distance=gcdf.get("learned_threshold",gcdf.get("threshold_m")),
            occupied_cell_flat=gcdf["start"]["cell"],gcdf_source_sha256=sha(evidence),scope="B1 marks the full floor occupied. These times assess swept material/voxel margins only; the separate production GCDF check rejects the common start.")
    result=dict(observations_geometry_s=comparisons,observation_savings_fraction=each,total_s=totals,
                combined_savings_fraction=reduction,any_observation_over_30pct=any(v>=.3 for a in each.values() for v in a.values()),
                both_observations_over_30pct=any(all(a[k]>=.3 for a in each.values()) for k in modes[1:]),
                combined_observations_over_30pct=any(v>=.3 for v in reduction.values()),
                B1=b1,physical_diagnostics_sha256=sha(folder/"physical_diagnostics.json"),
                physical_source_count=read(folder/"counterfactual_material_summary.json")["trials"],
                selected_for_private_sim_fraction=.5,deploy_to_task_planner=False)
    save_json(folder/"decision.json",result)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("folder",type=Path)
    a=p.parse_args();summary(a.folder)

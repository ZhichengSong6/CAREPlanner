"""Run and score the matched Round 12 mapping comparison in Gazebo."""

import argparse
import fcntl
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from compute_fixed_mount_mask import RobotGeometry
from round12_runtime import PIPELINE, prepare
from run_round11_b import run
from run_round8_regression import STUDY, immutable, load, save
from score_hard_floor import GRID, SHADOW_GRID, nearest_unknown, physical_streams
from score_round11_b import score
from slow_motion_attribution import archive_case


def register(workspace):
    root = workspace / STUDY / "612_round12/c"
    root.mkdir(parents=True,exist_ok=True)
    seed_source = workspace / STUDY / "612_round11/b/preregistration.json"
    old = load(seed_source)["rows"]
    def seed_for(case, repeat):
        values={r["seed"] for r in old if (r["group"],r["case"],r["repeat"])==("B5",case,repeat)}
        value,=values
        return value
    rows = []
    for n in (1,2,3):
        for group, case, scene, enabled, larger in (
            ("S0","014","baseline",False,False),("M0","014","baseline",True,False),
            ("M1","014","baseline",True,True),("M0c","014","height_clutter",True,False),
            ("S0d","010","baseline",False,False),("M0d","010","baseline",True,False)):
            rows.append(dict(round=12,series="c",stage="c5",kind="main",group=group,
                             case=case,scene=scene,repeat=n,seed=seed_for(case,n),
                             pipeline=PIPELINE,known_ground=False,no_return=enabled,
                             diagnostic_prior=larger))
    immutable(root/"preregistration.json",dict(rows=rows,simulation_budget_s=60,minimum_rtf=.9,
                                              full_world_contacts=True))
    return root, rows


def shadow_metrics(workspace, root, item):
    tag = item["tag"]
    score(workspace,root,item)
    measured = load(root/"metrics"/tag/"metrics.json")
    base = measured["S2_measured"]
    case, archive, _ = archive_case(workspace, tag)
    arm = measured["clock"]["arm_clock_ns"]
    end = arm+60_000_000_000
    if item["registered"]["no_return"]:
        model = RobotGeometry(case/"baseline/fixed/runtime/src/arm_description/urdf/Arm_with_self_filter_collision.urdf")
        links = sorted(set(model.geometry_by_link)-model.fixed_links)
        with ZipFile(archive) as z:
            t,q,_,grids,index,stamps,_ = physical_streams(z,model.joints,arm,end,SHADOW_GRID)
        distances,_ = nearest_unknown(model,links,q,grids,index)
        minimum = distances.min(axis=1)
        intervals = np.diff(np.r_[t,end])*1e-9
        physical=np.load(root/"metrics"/tag/(tag+"_physical.npz"))
        if not np.array_equal(physical["t_ns"],t):
            raise ValueError("Native main and shadow physical clocks do not agree")
        actual = physical["distances_m"].min(axis=1)
        depends = (minimum < .005) & (actual >= .005)
        snapshots = []
        for offset in (.5,1.,5.):
            sample = min(int(np.searchsorted(t,arm+round(offset*1e9))), len(t)-1)
            snapshots.append(dict(offset_s=offset,strict_free=int((grids[index[sample]]==1).sum()),
                                  source_stamp_ns=int(stamps[sample])))
        result=dict(strict_min_m=float(minimum.min()),below_strict_5mm_sim_s=float(intervals[minimum<.005].sum()),
                    requires_no_return_sim_s=float(intervals[depends].sum()),strict_free=snapshots)
    else:
        result=dict(strict_min_m=base["d_min_m"],
                    below_strict_5mm_sim_s=base["below_h_frames"]*.01, requires_no_return_sim_s=0.)
    result.update(tag=tag,requires_no_return_fraction=result["requires_no_return_sim_s"]/60.,
                  main_d_min_m=base["d_min_m"],penetration_bound_m=base["max_cell_penetration_m"])
    save(root/"metrics"/tag/"strict_shadow.json",result)
    return result


def excluded_diagnostic(workspace, root, tag):
    from score_hard_floor import score as physical_floor

    case, archive, _ = archive_case(workspace, tag)
    history=next(load(p) for p in (root/"attempts").glob("*.json")
                 if any(row["tag"]==tag for row in load(p)))
    entry=next(r for r in history if r["tag"]==tag)
    if entry["valid"] or entry["reason"]!="low_rtf":
        raise ValueError("Only complete, below-RTF windows are eligible for this separate diagnosis")
    start=load(root/"timing"/tag/"task_clock.json")["arm_clock_ns"]
    interval=start,start+60_000_000_000
    output=root/"excluded_diagnostics"/tag
    actual=physical_floor(workspace,tag,output,interval_ns=interval)
    geometry=RobotGeometry(case/"baseline/fixed/runtime/src/arm_description/urdf/Arm_with_self_filter_collision.urdf")
    topics=(GRID,SHADOW_GRID) if entry["registered"]["no_return"] else (GRID,)
    measures={}
    with ZipFile(archive) as z:
        for topic in topics:
            t,q,_,grids,index,stamps,_=physical_streams(z,geometry.joints,*interval,topic)
            counts=[]
            for dt in (.5,1.,5.):
                j=min(int(np.searchsorted(t,start+round(1e9*dt))),len(t)-1)
                counts.append(dict(offset_s=dt,free=int((grids[index[j]]==1).sum()),
                                   map_stamp_ns=int(stamps[j])))
            states=dict(free_at_times=counts)
            if topic==SHADOW_GRID:
                links=sorted(set(geometry.geometry_by_link)-geometry.fixed_links)
                d,_=nearest_unknown(geometry,links,q,grids,index)
                dl=d.min(axis=1)
                main=np.load(output/(tag+"_physical.npz"))
                if not np.array_equal(main["t_ns"],t):
                    raise ValueError("Different shadow sample time")
                gaps=np.diff(np.r_[t,interval[1]])*1e-9
                flags=(dl<.005)&(main["distances_m"].min(axis=1)>=.005)
                states.update(d_min_m=float(dl.min()),depends_on_no_return_s=float(gaps[flags].sum()))
            measures[topic]=states
    save(output/"diagnostic.json",dict(tag=tag,rtf=entry["rtf"],cohort_eligible=False,
         strict_success=entry["strict_success"],final_position_m=entry["final_position_error_m"],
         actual_d_min_m=actual["d_min_m"],actual_below_h_frames=actual["below_h_frames"],maps=measures))


def series(workspace, prepare_only, group):
    root, rows = register(workspace)
    prepare(workspace,Path(__file__).resolve().parents[2])
    selected=[r for r in rows if group is None or r["group"]==group]
    if prepare_only:
        for row in selected:
            print(json.dumps(run(workspace,("c",row["group"],row["case"],row["scene"],row["repeat"]),
                                 prepare=True,study_number=12)))
        return
    completed=[]
    lock=root.parents[1]/"612_round11/gazebo_series.lock"
    with lock.open("a") as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        for row in selected:
            for attempt in range(3):
                save(root/"progress.json",dict(completed=completed,active=row,attempt=attempt+1))
                trial=run(workspace,("c",row["group"],row["case"],row["scene"],row["repeat"]),study_number=12)
                print(json.dumps({k:trial.get(k) for k in ("tag","valid","reason","strict_success","rtf")}),flush=True)
                if trial["valid"]:
                    completed.append(trial)
                    break
                if trial["reason"] not in ("low_rtf","not_armed","startup_without_task_receipt","incomplete_physics_contact_capture"):
                    raise ValueError("Invalid Round 12 input identity: "+trial["reason"])
            else:
                raise ValueError("No valid trial for "+str(row))
        save(root/"progress.json",dict(completed=completed,active=None))
    for item in completed:
        shadow_metrics(workspace,root,item)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("workspace",type=Path)
    cli.add_argument("--prepare-only",action="store_true")
    cli.add_argument("--group",choices=("S0","M0","M1","M0c","S0d","M0d"))
    cli.add_argument("--measure-excluded")
    args=cli.parse_args()
    if args.measure_excluded:
        excluded_diagnostic(args.workspace,args.workspace/STUDY/"612_round12/c",args.measure_excluded)
    else:
        series(args.workspace,args.prepare_only,args.group)

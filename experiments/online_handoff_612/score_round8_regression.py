"""Score H6 with the frozen seventh-round operational definitions and the full physics journal."""

import argparse
import os
from pathlib import Path
from statistics import median
import subprocess
import sys

from audit_round7_r1 import pair, release_timing, samples
from collect_replan_receipts import collect
from report_round7_online import compile_window, flatten, table
from retain_round2 import retain
from run_round8_regression import STUDY, TOOLS, load, save


def run_step(name, args, env, artifact, stage, tag, workspace):
    if artifact.is_file():return
    with (stage/(tag+"."+name+".log")).open("w") as log:
        subprocess.run([sys.executable,"-B",str(TOOLS/(name+".py")),*map(str,args)],cwd=workspace,env=env,
                       stderr=subprocess.STDOUT,stdout=log,check=True)
    if not artifact.is_file():
        raise ValueError("Scorer completed without "+str(artifact))


def accepted(folder):
    windows=[]
    for p in sorted((folder/"attempts").glob("*.json")):
        rows=[r for r in load(p) if r["valid"]]
        if len(rows)>1:raise ValueError("multiple accepted runs for "+p.stem)
        windows.extend(rows)
    return windows


def group_table(rows):
    result=[]
    for group in ("baseline","g2"):
        for scene in ("clutter","empty"):
            part=[r for r in rows if r["stage"]==group and r["scene"]==scene]
            if not part:continue
            keys=sorted({key for r in part for key,val in r.items() if type(val) in (int,float,bool)
                         and key not in ("repeat",)})
            for key in keys:
                vals=[r[key] for r in part if type(r.get(key)) in (int,float,bool)]
                result.append({"configuration":group,"scene":scene,"windows":len(part),"metric":key,
                    "observed":len(vals),"median":median(vals),"minimum":min(vals),"maximum":max(vals)})
    return result


def score_window(workspace,folder,row):
    tag=row["tag"];phase=row["group"];stage=folder/phase;trial=workspace/".runtime_tmp"/tag
    dest=folder/"online";stage.mkdir(exist_ok=True,parents=True);dest.mkdir(exist_ok=True)
    out=dest/"windows"/(tag+".json")
    if out.is_file():
        result=load(out)
        if result["archive_sha256"]!=row["archive_sha256"]:raise ValueError("window archive changed")
        return result
    if phase=="g2":
        collect(trial,tag,folder.parent/"h1/live")
    for name in ("repeated_body","a2","window_scores","c0","round4_guards"):
        (stage/name).mkdir(exist_ok=True)
    study=workspace/STUDY;g1=study/"612_round7/g1/brake_start_envelope.json";f2=study/"612_round6/f2/tracking_speed_envelope.json"
    config=load(folder/"deployment.json")
    contact=folder.parent/"contacts"/tag/"window.json";full=load(contact)
    if full["whole_window_source_verified"] is not True or full["missing_ticks"] or row["physics_ticks"]!=full["expected_ticks"]:
        raise ValueError("Incomplete real-world contact evidence "+tag)
    env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",CARE_ROLLING_STUDY=str(trial),
             CARE_REPLAY_SOURCE="baseline",CARE_RUN_SCRATCH=str(trial/"scratch"),
             CARE_FIXED_MOUNT_AUDIT="true",CARE_TASK_REGION_OBSERVATION_AUDIT="true")
    common=["--workspace",workspace,"--output",stage]
    tasks=[
        ("score_hard_floor",[*common,*(["--envelope",g1] if phase=="g2" else []),tag],stage/(tag+"_summary.json")),
        ("score_start_motion",[*common,tag],stage/(tag+"_start_motion.json")),
        ("replay_floor_stops",[*common,tag],stage/(tag+"_floor_stops.json")),
        ("audit_body",["--tag",tag,"--output-dir",stage/"repeated_body","--mount-output-dir",stage],stage/"a2"/(tag+".json"))]
    for name,args,artifact in tasks:
        run_step(name,args,env,artifact,stage,tag,workspace)
    retain(workspace,study/"612_round2",stage,tag)
    tasks=[
        ("score_window",["--workspace",workspace,"--output",stage/"window_scores",tag],stage/"window_scores"/(tag+".json")),
        ("slow_motion_attribution",[*common,tag],stage/(tag+"_categories.json")),
        ("score_round4_window",["--workspace",workspace,"--stage",stage,tag],stage/"round4_guards"/(tag+".json"))]
    for name,args,artifact in tasks:
        run_step(name,args,env,artifact,stage,tag,workspace)
    g3=folder/"g3";g3.mkdir(exist_ok=True)
    r1=samples(stage,tag)
    timing=release_timing(workspace,stage,r1,g3)
    projection=dict(tag=tag,configuration=phase,scene=row["scene"],repeat=row["repeat"],r1_calculated=r1["computations"],
        r1_published=r1["scheduled"],archive_sha256=r1["archive_sha256"],observation_sha256=r1["observation_sha256"])
    if projection["archive_sha256"]!=row["archive_sha256"]:raise ValueError("wrong R1 archive")
    save(g3/"r1"/(tag+".json"),dict(**projection,issued=r1["actions"],generation=r1["generations"],
                                    native_frontiers=r1["source_frontiers"],liveness=timing))
    projections=[{k:load(p)[k] for k in projection} for p in sorted((g3/"r1").glob("*.json"))]
    table(g3/"r1_by_window.csv",projections)
    receipt=load(trial/"baseline/runs"/(tag+".json"))
    chosen=dict(tag=tag,stage=phase,scene=row["scene"],repeat=row["repeat"],archive_sha256=row["archive_sha256"])
    result,missing=compile_window(workspace,folder,dest,(chosen,trial,receipt),g1,load(f2),contact)
    if result is None:raise ValueError("missing H6 metrics "+str(missing))
    if not result["G3"]["available"] or result["S3"]["world_contact_physics_ticks"]!=row["physics_ticks"]:
        raise ValueError("H6 liveness or contact join missing")
    result.update(configuration=("F1+F2" if phase=="baseline" else "F1+G2+H1+speed_cap"),
                  native_build_sha256=config["groups"][phase]["identifiers"])
    save(out,result)
    return result


def report(folder):
    accepted_rows=accepted(folder)
    cases={q["tag"]:q for q in accepted_rows}
    data=[load(p) for p in sorted((folder/"online/windows").glob("*.json")) if p.stem in cases]
    flat=[flatten(r) for r in data]
    if flat:
        table(folder/"windows.csv",flat)
        table(folder/"median_range.csv",group_table(flat))
    bins={}
    for r in data:
        case=cases[r["tag"]]
        bins.setdefault((r["scene"],r["repeat"]),{})[r["stage"]]=case
    differences=[]
    for pair_key,two in sorted(bins.items()):
        if not {"baseline","g2"}<=set(two):continue
        before,after=(samples(folder/phase,two[phase]["tag"]) for phase in ("baseline","g2"))
        for entry in pair(before,after):
            differences.append(dict(scene=pair_key[0],repeat=pair_key[1],old=before["tag"],new=after["tag"],**entry))
    if differences:table(folder/"r1_opportunity_pairs.csv",differences)
    save(folder/"status.json",dict(valid=len(accepted_rows),scored=len(data),target=12,
        pending=[tag for tag in cases if not any(r["tag"]==tag for r in data)],
        complete=len(accepted_rows)==len(data)==12))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace",type=Path,required=True)
    p.add_argument("tags",nargs="*")
    a=p.parse_args();root=a.workspace.resolve();folder=root/STUDY/"612_round8/h6"
    for row in accepted(folder):
        if not a.tags or row["tag"] in a.tags:
            score_window(root,folder,row)
    report(folder)

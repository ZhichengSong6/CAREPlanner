"""Pre-register fresh, envelope-limited planned and interrupted stop trials."""
import argparse
from pathlib import Path

import numpy as np
from brake_start_trials import ACCEL, EDGES, MODEL, STUDY, RobotGeometry, joint_limits, pose_floor, read
from calibrate_tracking_envelope import save_json, sha


def design(root, work, dataset, repeat, seed):
    old = root / STUDY / "612_round7/g1"
    output = root / STUDY / "612_round8/h2" / dataset / "design.json"
    if output.exists():
        data = read(output)
        if data["seed"] != seed or data["repeat_per_link_bin"] != repeat:
            raise ValueError("Cannot overwrite the registered trial design")
        return data
    if dataset.endswith("_long"):
        original=read(output.parents[1]/dataset[:-5]/"design.json")
        rows=[]
        for initial in original["rows"]:
            if initial["kind"]!="planned_stop":
                continue
            t=initial["planned_stop_phase_s"]
            rows.append(dict(initial,origin_index=initial["index"],split=dataset,
                             planned_trigger_phase_s=t+3.5,endpoint_hold_s=4.1))
        result=dict(original,schema="care_h2_physical_design_v1",cohort=dataset,
                    seed=seed,rows=rows,repeat_per_link_bin=repeat,planned_stops=len(rows),
                    parent_design_sha256=sha(output.parents[1]/dataset[:-5]/"design.json"),
                    minimum_planned_hold_s=3.5,
                    role="Pre-enrolled complete long holds for every planned endpoint in the parent partition")
        save_json(output,result)
        output.with_suffix(".sha256").write_text(sha(output)+"\n")
        return result
    model_path = old / "v3_age50_brake_start.json"
    model = read(model_path)
    template = read(old / "main/design.json")
    candidates = [r for cohort in ("main","external","domain_train","domain_validation")
                  for r in read(old / cohort / "design.json")["rows"]]
    links = template["links"]
    levers = np.array([model["links"][l]["lever_m"] for l in links])
    caps = np.array([model["links"][l]["max_calibrated_speed_mps"] for l in links])
    rng = np.random.default_rng(seed)
    historical = list(candidates)
    for index in rng.integers(0,len(historical),size=5000):
        vector = rng.normal(0.,1.,7)
        vector /= np.max(np.abs(vector))
        candidates.append(dict(historical[index],direction=vector.tolist()))
    directions = np.array([r["direction"] for r in candidates])
    per_unit = np.abs(directions) @ levers.T
    common = np.min(caps / np.maximum(per_unit, 1e-12), axis=1)
    q = np.array([r["q_initial"] for r in candidates])
    geo = RobotGeometry(work / MODEL)
    lim = joint_limits(geo)
    rows = []
    kinds=("planned_stop","decel_stop","cruise_stop","start_stop")
    for il,link in enumerate(links):
        for b in range(1,len(EDGES)):
            lo, hi = EDGES[b-1], min(EDGES[b],caps[il])
            if not lo < hi:
                continue
            for rep in range(repeat):
                # Include the upper part of the terminal measured bin. Once a
                # scenario is drawn, physical over-coverage is always counted.
                frac = rng.uniform(.80,.90) if rep%3==0 else rng.uniform(.30,.70)
                if rep%3==1 and hi==caps[il]: frac=rng.uniform(.91,.96)
                requested = lo + frac*(hi-lo)
                plateau = rng.uniform(.14,.25)
                joint_arc=np.min(np.where(directions>0,lim[:,1]-.10-q,q-lim[:,0]-.10)
                                 /np.maximum(np.abs(directions),1e-12),axis=1)
                feasible=.5*ACCEL*(-plateau+np.sqrt(plateau**2+4*joint_arc/ACCEL))
                limit=np.minimum(.986*common,.985*feasible)*per_unit[:,il]
                kind=kinds[(il+b+rep)%len(kinds)]
                # Rank proposals by the requested speed first. If the coupled
                # joint range or ground prevents that peak, retain the shortfall
                # against the original target and stay inside the same stratum.
                ranked=np.argsort(-np.minimum(requested,limit)-rng.random(len(limit))*1e-8)
                for index in ranked:
                    target=min(requested,float(limit[index]))
                    if target<=lo:
                        raise ValueError(f"No admissible trajectory in {link}/{b}")
                    p=float(target/per_unit[index,il])
                    ramp=p/ACCEL
                    t_end=2*ramp+plateau
                    if kind=="planned_stop":
                        trigger=t_end+rng.uniform(.76,1.04)
                    elif kind=="decel_stop":
                        trigger=ramp+plateau+rng.uniform(.04,.94)*ramp
                    elif kind=="start_stop":
                        trigger=rng.uniform(.05,.90)*ramp
                    else:
                        trigger=ramp+rng.uniform(.22,.87)*plateau
                    row=dict(index=len(rows),kind=kind,split=dataset,pose=candidates[index]["pose"],
                             q_initial=q[index].tolist(),direction=directions[index].tolist(),
                             acceleration=ACCEL,plateau_s=float(plateau),peak_rad_s=p,
                             requested_peak_rad_s=p,requested_tier=b,target_link=link,
                             target_link_bin=b,target_peak_mps=float(target),
                             original_target_mps=float(requested),
                             planned_trigger_phase_s=float(trigger),planned_stop_phase_s=float(t_end),
                             endpoint_hold_s=1.6,post_stop_hold_s=.20)
                    if pose_floor(geo,row)>.004:
                        rows.append(row)
                        break
    rng.shuffle(rows)
    result=dict(template,cohort=dataset,seed=seed,rows=rows,repeat_per_link_bin=repeat,
                schema="care_h2_physical_design_v1",g1_source_sha256=sha(model_path),
                target_speed_caps_mps=dict(zip(links,caps)),planned_stops=sum(r["kind"]=="planned_stop" for r in rows),
                minimum_planned_hold_s=.76)
    save_json(output,result)
    with output.with_suffix(".sha256").open("w") as f:
        f.write(sha(output)+"\n")
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace",required=True,type=Path)
    p.add_argument("--dataset",choices=("training","independent","training_long","independent_long"),required=True)
    p.add_argument("--repeat",type=int,required=True)
    p.add_argument("--seed",type=int,required=True)
    a=p.parse_args()
    m=design(a.workspace.resolve(),Path(__file__).resolve().parents[2],a.dataset,a.repeat,a.seed)
    print(m["cohort"],len(m["rows"]),"planned complete",m["planned_stops"])

"""Check every retained fully visible D3 viewpoint on its own frozen native map."""
import argparse
import contextlib
import csv
import hashlib
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

from observation_feasibility import CASE, FrozenObservation, kernel, read, save, sha
from observation_native_replay import OfflineGates, curves, measured_brake
from observation_routes import existing_planner, frozen_imports


def pose_key(q):
    return tuple(np.round(q, 10))


def endpoints(dossier):
    unique = {}
    for p in dossier["representatives"]:
        if not p["fast_body_filter"] or not p["clear_positive_heads"]:
            continue
        key = pose_key(p["q_rad"])
        row = unique.setdefault(key, dict(q=p["q_rad"], pose_ids=[], heads=set(),
                                          G_mm=max(p["margins_m"][h] for h in p["clear_positive_heads"])*1000))
        row["pose_ids"].append(p["pose_id"])
        row["heads"].update(p["clear_positive_heads"])
    for row in unique.values():
        row["heads"] = sorted(row["heads"])
    return list(unique.values())


def candidates(row, original, prior):
    target = row["q"]
    key = pose_key(target)
    paths = []
    for i, route in enumerate(original["routes"]):
        if not route["returned_route"]:
            continue
        path = route["search"]["route"]
        if pose_key(path["terminal"]) == key:
            paths.append(("archived_roadmap_" + str(i), list(path["waypoints"][:-1]) + [target]))
    paths.append(("direct_bounded", [target]))
    for i, route in enumerate(original["routes"]):
        if route["returned_route"] and pose_key(route["q_target"]) == key:
            paths.append(("roadmap_then_exact_" + str(i), list(route["search"]["route"]["waypoints"]) + [target]))
    # A signed prefix to an already reached viewpoint may serve as an incumbent route.
    # Recheck the connector to the specific requested q before crediting it.
    for owner, path in sorted(prior, key=lambda x: max(abs(np.asarray(x[1][-1])-target)))[:3]:
        paths.append(("via_verified_pose_" + str(owner), path + [target]))
    seen = set()
    for method, path in paths:
        compressed = []
        for q in path:
            if not compressed or pose_key(q) != pose_key(compressed[-1]):
                compressed.append(q)
        compressed[-1] = target
        identity = tuple(map(pose_key, compressed))
        if identity not in seen:
            seen.add(identity)
            yield method, compressed


def curve_key(curve):
    return hashlib.sha256(np.ascontiguousarray(np.column_stack(curve),dtype="<f8").tobytes()).hexdigest()


def main(root, out, scratch, target_id):
    folder = out / "endpoint_audits" / str(target_id)
    receipts = folder / "receipts"
    receipts.mkdir(parents=True, exist_ok=True)
    dossier = read(out / ("dossier_%d.json" % target_id))
    options = endpoints(dossier)
    summary = dict(target=target_id, dossier_sha256=sha(out / ("dossier_%d.json" % target_id)),
                   distinct_visible_poses=len(options), decisions=[],
                   joint_identity="1e-10 rad per joint; q is a measured-search representative, with aliases listed",
                   scope="Every retained viewpoint matching the body filter and full-cube FOV/LOS. Routes end at the requested q. "
                         "Subsequent waypoints use ideal rest under the frozen map. Finite route failures are bounded-search results.")
    if not options:
        save(folder / "endpoints.json",summary)
        return
    row=read(out / ("pose_%d.json" % target_id))["target"]
    scene=FrozenObservation(root,row,kernel(root,scratch))
    original=read(out / ("roadmap_%d.json" % target_id))
    rt=scene.runtime
    dist=str(rt/"devel/lib/python3/dist-packages")
    sys.path.insert(0,dist)
    for key, prefix in (("ROS_PACKAGE_PATH",rt/"src"),("PYTHONPATH",dist),("LD_LIBRARY_PATH",rt/"devel/lib")):
        os.environ[key]=str(prefix)+":"+os.environ.get(key,"")
    frozen_imports(scene)
    addressed={pose_key(z["q_target"]) for z in original["routes"]}
    addressed.update(pose_key(z["search"]["route"]["terminal"]) for z in original["routes"] if z["returned_route"])
    missing=[p["q"] for p in options if pose_key(p["q"]) not in addressed]
    extra_file=folder/"extra_numeric_routes.json"
    if missing:
        if extra_file.is_file():
            extra=read(extra_file)
            if [pose_key(r["q_target"]) for r in extra["routes"]]!=list(map(pose_key,missing)):
                raise ValueError("Cached supplemental roadmap has different targets")
        else:
            extra=existing_planner(scene, missing)
            save(extra_file,extra)
        original["routes"]+=extra["routes"]
    summary.update(frozen_map_sha256=scene.grid_sha,archive_sha256=scene.archive_sha,
                   supplemental_roadmap_requests=len(missing))
    prior=[]
    curve_cache={}
    scope=dict(map_sha256=scene.grid_sha, archive_sha256=scene.archive_sha,
               native_replay_sha256=sha(Path(__file__).with_name("observation_native_replay.py")),
               viewpoint_replay_sha256=sha(Path(__file__)))
    with contextlib.ExitStack() as stack:
        work=Path(tempfile.mkdtemp(prefix="endpoints_",dir=scratch))
        gates=OfflineGates(scene,root,out,work,stack)
        scope["checkpoint"]=gates.provenance["model"]
        summary["native"]=gates.provenance

        def check(curve):
            signature=curve_key(curve)
            if signature not in curve_cache:
                p=receipts/(signature+".json")
                if p.is_file():
                    evidence=read(p)
                    if evidence["scope"]!=scope or evidence["curve_sha256"]!=signature:
                        raise ValueError("Cached curve belongs to another map, model or replay")
                else:
                    result=gates.evaluate(curve)
                    evidence=dict(scope=scope,curve_sha256=signature,result=result,duration_s=float(curve[0][-1]))
                    tmp=p.with_suffix(".tmp")
                    save(tmp,evidence)
                    tmp.replace(p)
                curve_cache[signature]=evidence
            return signature,curve_cache[signature]

        braking=measured_brake(scene.q0,scene.dq)
        initial, evidence=check(braking)
        if not evidence["result"]["passed"]:
            raise ValueError("Historic initial brake failed")
        stop=braking[1][-1]
        summary["initial_brake_curve"]=initial
        for idx,candidate in enumerate(sorted(options,key=lambda p:max(abs(np.asarray(p["q"])-scene.q0)))):
            q=np.asarray(candidate["q"])
            # Certify the endpoint itself at rest in the same frozen map before searching its approaches.
            zeros=np.zeros((2,len(q)))
            endpoint, evidence=check((np.array([0.,.10]),np.stack([q,q]),zeros,zeros))
            decision=dict(**candidate,initial_brake=initial,endpoint_audit=endpoint,
                          endpoint_certified=bool(evidence["result"]["passed"]),reached=False,
                          lower_bound_0p05_rad=int(np.ceil(max(abs(q-scene.q0))/.05)),
                          attempted_paths=[],closest_certified_q=stop.tolist(),
                          closest_certified_inf_rad=float(max(abs(stop-q))))
            if decision["endpoint_certified"]:
                for method, path in candidates(candidate,original,prior):
                    current=stop
                    checked=[]
                    reached=True
                    nominal_s=float(braking[0][-1])
                    for waypoint in path:
                        waypoint=np.asarray(waypoint)
                        for curve in curves(current,waypoint):
                            digest, proof=check(curve)
                            checked.append(digest)
                            if not proof["result"]["passed"]:
                                reached=False
                                break
                            distance=float(max(abs(curve[1][-1]-q)))
                            if distance<decision["closest_certified_inf_rad"]:
                                decision.update(closest_certified_inf_rad=distance,
                                                closest_certified_q=curve[1][-1].tolist())
                            nominal_s+=proof["duration_s"]
                        if not reached:
                            break
                        current=waypoint
                    decision["attempted_paths"].append(dict(method=method,waypoints=path,curves=checked,
                                                            reached=reached,certified_schedule_s=nominal_s))
                    if reached:
                        if not checked or max(abs(current-q))>1e-10:raise ValueError("Wrong reached endpoint")
                        decision["reached"]=True
                        prior.append((candidate["pose_ids"][0],path))
                        break
            summary["decisions"].append(decision)
            save(folder/"endpoints.json",summary)
            print("endpoint",target_id,idx+1,"/",len(options),decision["reached"],"unique curves",len(curve_cache),flush=True)
        summary["unique_curves"]=len(curve_cache)
        summary["certified_viewpoints"]=sum(x["endpoint_certified"] for x in summary["decisions"])
        summary["reachable_viewpoints"]=sum(x["reached"] for x in summary["decisions"])
        summary["complete"]=len(options)==len(summary["decisions"])
        save(folder/"endpoints.json",summary)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace",type=Path,required=True)
    p.add_argument("--target",type=int,choices=(1,2,3),required=True)
    p.add_argument("--scratch",type=Path,required=True)
    a=p.parse_args();root=a.workspace.resolve();scratch=a.scratch.resolve()
    scratch.mkdir(parents=True,exist_ok=True)
    main(root,root/CASE/"612_round4/d3",scratch,a.target)

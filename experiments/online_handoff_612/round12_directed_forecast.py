"""Recompute write times along the original nine-segment experimental path."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from h4_scene import Scene
from i4_replay_profile import Curve
from run_round8_regression import STUDY, digest, load, save


def forecast(root, entry, target=16937):
    scene = Scene(root, "height_clutter")
    scene.load_source_clock(entry["source_window"])
    # The registered grouped segments overlap for transport. The old profile
    # stores the identical physical q(t) contiguously for the optical replay.
    profile=Path(entry["source_profile"])
    curve=Curve(load(profile))
    origin=scene.tick["map_origin_ros_ns"]
    shots=defaultdict(list)
    for row in scene.tick["head_source_identities"]:
        elapsed=row["fused_stamp_ns"]-origin
        if 0 < row["relative_ns"] <= 20_000_000_000 and 0 <= elapsed <= 20_000_000_000:
            shots[(row["fused_stamp_ns"],row["input_sha256"])].append(row)
    first={}
    for (fused, digest_key), items in sorted(shots.items()):
        offsets=np.asarray([item["physical_stamp_ns"]-origin for item in items])*1e-9
        q,_=curve.sample(offsets)
        bodies,cameras=scene.optics.frames(q)
        output=[]
        for i,item in enumerate(items):
            head=cameras[i,item["head"]]
            evidence=np.zeros_like(scene.grid,dtype=np.uint8)
            rays=scene.optics.rays(bodies[i],head)
            native,pixel,surface=scene.optics.map_rays(head,rays,no_return=evidence)
            output.append(dict(finite_result=int(native[target]), no_return_free=bool(evidence[target]),
                               head=item["head"], source_ns=item["physical_stamp_ns"], strict_pixel=int(pixel[target])))
        for rule in ("strict","corrected"):
            if rule in first:
                continue
            witnesses=[r for r in output if r["finite_result"] or (rule=="corrected" and r["no_return_free"])]
            if witnesses:
                state=2 if any(r["finite_result"]==2 for r in witnesses) else 1
                first[rule]=dict(state=state,fused_s=(fused-origin)*1e-9, packet_clock_sha256=digest_key,
                                 source_rows=witnesses)
        if len(first)==2:
            break
    registered=Path(entry["execution_profile"])
    return dict(source_window=entry["source_window"],target=target,segments=len(load(registered)["segments"]),duration_s=curve.total,
                original_curve_sha256=digest(profile),grouped_curve_sha256=digest(registered),
                preregistered_old_prediction_s=entry["first_predicted_fused_s"],
                predictions=first,initial_target_state=int(scene.grid[target]),online_write=None)


if __name__=="__main__":
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("workspace",type=Path)
    args.add_argument("out",type=Path)
    parsed=args.parse_args()
    base=parsed.workspace/STUDY/"612_round11/d/preregistration.json"
    signed=load(base)
    rows=load(base.parent/"q1_preregistration.json")["results"]
    planned=[dict(x,source_window=r["source_window"],source_profile=r["source_profile"])
             for x,r in zip(signed["forecasts"],rows)]
    parsed.out.mkdir(parents=True,exist_ok=True)
    save(parsed.out/"predictions.json",[forecast(parsed.workspace,x) for x in planned])

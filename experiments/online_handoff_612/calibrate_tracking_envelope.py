"""Calibrate same-material-point tracking displacement from time-aligned, archived robot states."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

import numpy as np

from audit_mount_envelope import open_bag
from compute_fixed_mount_mask import RobotGeometry
from slow_motion_attribution import STUDY, archive_case, rows
from unknown_distance_tracking import aligned_positions


JOINT_TOPIC = "/care_arm/joint_states"
SPEED_EDGES = (0.01, 0.1, 0.3)
SPEED_LABELS = ("at_most_0.01", "over_0.01_to_0.10", "over_0.10_to_0.30", "over_0.30")
SLOP = 0.001
CYLINDER_VERTICES = 32
MODEL = Path("src/arm_description/urdf/Arm_with_self_filter_collision.urdf")


def sha(path):
    with Path(path).open("rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as tmp:
        json.dump(data, tmp, indent=2, allow_nan=False)
        tmp.write("\n")
    os.replace(tmp.name, path)


def primitive_samples(p, vertices=CYLINDER_VERTICES):
    g = p["geometry"]
    if p["type"] == "box":
        xyz = np.array([[x,y,z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * np.asarray(g.size) / 2
        error = 0.
    elif p["type"] == "cylinder":
        theta = 2 * np.pi * np.arange(vertices) / vertices
        rim = np.column_stack((g.radius * np.cos(theta), g.radius * np.sin(theta)))
        xyz = np.vstack([np.column_stack((rim,np.full(vertices,z))) for z in (-g.length / 2,g.length / 2)])
        # Each point of each rim is within the chord sagitta of this inscribed
        # polygon. The entire solid is the convex hull of the two end rims.
        error = g.radius * (1 - math.cos(math.pi / vertices))
    else:
        raise ValueError("A certified whole-surface rule is required for " + p["type"])
    return xyz @ p["origin"][:3,:3].T + p["origin"][:3,3], error


def displacements(ref, measured, primitives):
    """Lower/upper maximum displacement over every material point of one rigid link."""
    delta_rotation = ref[:,:3,:3] - measured[:,:3,:3]
    delta_translation = ref[:,:3,3] - measured[:,:3,3]
    # For two proper 3-D rotations, their difference has singular values
    # (s,s,0), so its operator norm is Frobenius / sqrt(2).
    scale = np.sqrt(np.sum(delta_rotation ** 2,axis=(1,2)) / 2)
    low = np.zeros(len(ref)); upper = np.zeros(len(ref))
    for pts, sagitta in primitives:
        delta = pts @ np.swapaxes(delta_rotation,1,2) + delta_translation[:,None,:]
        sampled = np.sqrt(np.max(np.einsum("fij,fij->fi",delta,delta),axis=1))
        low = np.maximum(low,sampled)
        upper = np.maximum(upper,sampled + scale * sagitta)
    return low,upper


def reference_stream(z, joint_order):
    source = list(rows(z, "low_level_reference_state"))
    if not source:
        raise ValueError("Missing issued low-level reference")
    all_records = []
    for row in source:
        names = tuple(row["field.name" + str(i)] for i in range(len(joint_order)))
        ids = [names.index(j) for j in joint_order]
        stamp = int(row["field.header.stamp"])
        q = tuple(float(row["field.position" + str(j)]) for j in ids)
        v = tuple(float(row["field.velocity" + str(j)]) for j in ids)
        all_records.append((stamp,q,v))
    return all_records


def measured_stream(z, joints):
    data = z.read("run/geometry_observations.bag")
    measured = {}
    count = 0
    with open_bag(data) as bag:
        for _,m,_ in bag.read_messages(topics=[JOINT_TOPIC]):
            q = tuple(m.position[m.name.index(j)] for j in joints)
            t = m.header.stamp.to_nsec()
            if t in measured and q != measured[t]:
                raise ValueError("Conflicting measured positions at one header timestamp")
            measured[t] = q
            count += 1
    ts = np.array(sorted(measured),dtype=np.int64)
    return ts, np.array([measured[int(t)] for t in ts]), count, hashlib.sha256(data).hexdigest()


def aligned_frames(records, mt, q_measured, lo, hi):
    # Keep every unique timestamp in either topic. On measured-only frames the
    # most recently published reference is the real zero-order-held command.
    # Different references published at one stamp also remain individual samples.
    unique = {}; distinct = {}
    for t,q,v in records:
        unique[t] = (q,v)
        if lo <= t <= hi:
            distinct.setdefault(t,set()).add((q,v))
    rt = np.array(sorted(unique),dtype=np.int64)
    if len(rt) == 0 or len(mt) < 2:
        raise ValueError("Missing state stream")
    ref = np.array([unique[int(t)][0] for t in rt])
    vel = np.array([unique[int(t)][1] for t in rt])
    t = np.union1d(rt[(lo<=rt)&(rt<=hi)],mt[(lo<=mt)&(mt<=hi)])
    if not len(t) or t[0]<rt[0] or t[0]<mt[0] or t[-1]>mt[-1]:
        raise ValueError("Recorded streams do not bound every in-window state frame")
    rid = np.searchsorted(rt,t,side="right")-1
    q_ref = ref[rid]
    speed = np.abs(vel[rid]).max(axis=1)
    is_ref = rt[rid] == t
    is_measured = np.isin(t,mt)
    actual,gaps = aligned_positions(mt, q_measured, t)
    alternate = [(stamp, q, v) for stamp, values in distinct.items()
                 for q,v in sorted(values) if (q,v) != unique[stamp]]
    if alternate:
        at=np.array([rec[0] for rec in alternate],dtype=np.int64)
        where=np.searchsorted(t,at)
        actual=np.vstack([actual,actual[where]])
        gaps=np.r_[gaps,gaps[where]]
        is_measured=np.r_[is_measured,is_measured[where]]
        is_ref=np.r_[is_ref,np.ones(len(at),dtype=bool)]
        q_ref=np.vstack([q_ref,np.array([rec[1] for rec in alternate])])
        speed=np.r_[speed,np.abs(np.array([rec[2] for rec in alternate])).max(axis=1)]
        t=np.r_[t,at]
    order=np.argsort(t,kind="stable")
    frame_count=sum(lo<=rec[0]<=hi for rec in records)
    info = dict(in_window_reference_messages=frame_count,reference_unique_stamps=len(distinct),
                distinct_additional_references_at_same_stamp=len(alternate),
                identical_reference_republications=frame_count-len(distinct)-len(alternate),
                measured_unique_stamps=int(np.sum((lo<=mt)&(mt<=hi))),
                same_header_frames=int((is_ref & is_measured).sum()),
                reference_only_frames=int((is_ref & ~is_measured).sum()),
                measured_only_frames=int((~is_ref & is_measured).sum()),
                measured_max_interpolation_bracket_ns=int(gaps.max()),
                max_issued_reference_age_at_measured_frame_ns=int((t[:len(rid)]-rt[rid]).max()))
    if not (np.isfinite(q_ref).all() and np.isfinite(actual).all() and np.isfinite(speed).all()):
        raise ValueError("Nonfinite tracking sample")
    return t[order], q_ref[order], actual[order], speed[order], info


def stats(xs):
    if not len(xs):
        return {"samples":0,"p99_m":None,"p999_m":None,"max_m":None}
    p99,p999=np.percentile(xs,[99,99.9])
    return dict(samples=len(xs),p99_m=float(p99),p999_m=float(p999),max_m=float(np.max(xs)))


def calibration(links, payloads):
    speed = np.concatenate([d["speed"] for d in payloads])
    upper = np.vstack([d["upper"] for d in payloads])
    lower = np.vstack([d["lower"] for d in payloads])
    bins = np.digitize(speed, SPEED_EDGES, right=True)
    result={}
    for i,link in enumerate(links):
        values=stats(upper[:,i])
        values.update(sampled_surface=stats(lower[:,i]),max_bound_gap_m=float(np.max(upper[:,i]-lower[:,i])),
                      tracking_inflation_m=values["p999_m"]+SLOP,
                      speed_bins={k:stats(upper[bins==j,i]) for j,k in enumerate(SPEED_LABELS)})
        result[link]=values
    return result


def resolve(root,tag,case_root=None):
    if case_root is None:
        case,z,_ = archive_case(root,tag)
    else:
        case = case_root / tag
        z, = (case/"baseline/fixed/runtime").glob("*live_"+tag+".zip")
    record = json.loads((case/"baseline/runs"/(tag+".json")).read_bytes())
    model = case/"baseline/fixed/runtime"/MODEL
    if not model.exists():
        model = root/STUDY/"612_round2/replay_runtime"/MODEL
    manifest=case/"baseline/versions"/tag/"runtime_sha256.json"
    if not manifest.is_file():
        manifest=Path(record["runtime_manifest"])
    expected=json.loads(manifest.read_bytes())["runtime/"+str(MODEL)]
    if sha(model)!=expected or sha(z)!=record["result"]["archive_sha256"]:
        raise ValueError("The archived executable inputs do not match the signed run: "+tag)
    return case,z,record,model


def run_window(item):
    root,stage,tag,scene,out,case_root = item
    case,archive,record,model=resolve(root,tag,case_root)
    geometry=RobotGeometry(model)
    links=sorted({p["link"] for p in geometry.primitives} - set(geometry.fixed_links))
    parts={link:[primitive_samples(p) for p in geometry.primitives if p["link"]==link] for link in links}
    with ZipFile(archive) as z:
        mark=json.loads(z.read("run/goal_stop_status.json"))["benchmark_window"]
        win=record["result"]["benchmark_window"]
        if any(mark[k]!=win[k] for k in ("start_ros_ns","end_ros_ns")):
            raise ValueError("Control manifest and recording use distinct task windows")
        m,q,raw_count,bag_sha=measured_stream(z,geometry.joints)
        refs=reference_stream(z,geometry.joints)
    t,ref,actual,speed,info=aligned_frames(refs,m,q,mark["start_ros_ns"],mark["end_ros_ns"])
    ref_fk=geometry.poses(links,ref); actual_fk=geometry.poses(links,actual)
    lower=np.zeros((len(t),len(links)));upper=np.zeros_like(lower)
    for idx,link in enumerate(links):
        for i in range(0,len(t),384):
            sub=slice(i,i+384)
            lower[sub,idx],upper[sub,idx]=displacements(ref_fk[link][sub],actual_fk[link][sub],parts[link])
    data=out/"frames"/(tag+".npz");data.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(data,t_ns=t,speed=speed,lower=lower,upper=upper)
    receipt=dict(tag=tag,stage=stage,scene=scene,archive_sha256=record["result"]["archive_sha256"],urdf_sha256=geometry.sha,
                 recorded_bag_sha256=bag_sha,reference_archive_member="run/low_level_reference_state.csv",
                 reference_stream_scope="issued low-level command",measurement_topic=JOINT_TOPIC,
                 raw_measured_messages_in_bag=raw_count,frames_sha256=sha(data),links=links,samples=len(t),
                 start_ros_ns=mark["start_ros_ns"],end_ros_ns=mark["end_ros_ns"],**info)
    save_json(out/"windows"/(tag+".json"),receipt)
    print(tag,len(t),flush=True)
    return receipt


def aggregate(out,receipts,compare=None):
    signature={r["urdf_sha256"] for r in receipts}
    linksets={tuple(r["links"]) for r in receipts}
    if len(signature)!=1 or len(linksets)!=1:
        raise ValueError("Mixed kinematics in one calibration")
    links=next(iter(linksets));payloads=[]
    for r in receipts:
        path=out/"frames"/(r["tag"]+".npz")
        if sha(path)!=r["frames_sha256"]:raise ValueError("Changed frame evidence")
        with np.load(path) as f:payloads.append({k:f[k] for k in ("upper","lower","speed")})
    vals=calibration(links,payloads)
    base=dict(urdf_sha256=next(iter(signature)),sample_count=sum(r["samples"] for r in receipts),
              window_count=len(receipts),speed_unit="rad/s",speed_metric="max abs of issued reference joint velocities",
              speed_edges=list(SPEED_EDGES),speed_bins=list(SPEED_LABELS),
              point_metric="maximum same-material-point displacement over each moving link's closed collision solids",
              source_code_sha256=sha(Path(__file__)),window_counts=dict(Counter(r["stage"] for r in receipts)),
              frames="union of measured and issued ROS header frames, plus distinct same-stamp reference commands; measured interpolation only between adjacent actual headers, issued reference held at unmatched measured frames",
              surface_certificate="Boxes use exact corners. Cylinder end rims use 32 azimuths, padded by radius*(1-cos(pi/32))*norm(R_ref-R_actual,2). Both maxima are over convex solids.",
              windows=receipts)
    if compare is not None:
        trained=json.loads(compare.read_text())
        if trained["schema"]!="care_tracking_envelope_v1" or trained["urdf_sha256"]!=base["urdf_sha256"]:
            raise ValueError("Calibration and validation robot identities differ")
        if {r["tag"] for r in trained["windows"]}&{r["tag"] for r in receipts}:
            raise ValueError("Validation window appears in calibration")
        base.update(schema="care_tracking_envelope_validation_v1",training_sha256=sha(compare),links={})
        upper=np.vstack([p["upper"] for p in payloads])
        lower=np.vstack([p["lower"] for p in payloads])
        for i,link in enumerate(links):
            margin=trained["links"][link]["tracking_inflation_m"]
            confirmed = int(np.count_nonzero(lower[:, i] > margin))
            possible = int(np.count_nonzero(upper[:, i] > margin))
            base["links"][link]=dict(**vals[link],frozen_tracking_inflation_m=margin,
                                     samples_over_frozen_margin=possible,
                                     sampled_surface_confirmed_over_margin=confirmed,
                                     geometric_bound_only_over_margin=possible-confirmed)
        save_json(out/"tracking_validation.json",base)
        return base
    base.update(schema="care_tracking_envelope_v1",links=vals,
                uniform_tracking_inflation_m=max(x["tracking_inflation_m"] for x in vals.values()),
                added_margin_m=SLOP,online_rule="max(existing_UNKNOWN_center_inflation_m, tracking_inflation_m)")
    save_json(out/"tracking_envelope.json",base)
    with (out/"by_link_and_speed.csv").open("w") as stream:
        writer=csv.DictWriter(stream,fieldnames=["link","speed","samples","p99_m","p999_m","max_m"])
        writer.writeheader()
        for link,d in vals.items():
            for k,s in d["speed_bins"].items():writer.writerow(dict(link=link,speed=k,**s))
    return base


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--inventory",type=Path)
    parser.add_argument("--case-root",type=Path)
    parser.add_argument("--tags",nargs="+")
    parser.add_argument("--validate",type=Path)
    parser.add_argument("--workers",type=int,default=3)
    args=parser.parse_args();root=args.workspace.resolve();out=args.output.resolve()
    inventory=(args.inventory or root/STUDY/"612_round4/tracking_and_unknown_64_windows.csv")
    with inventory.open() as stream:items=list(csv.DictReader(stream))
    if args.tags:
        chosen={i["tag"]:i for i in items}
        items=[chosen.get(t,dict(tag=t,stage="held_out",scene="from_source_manifest")) for t in args.tags]
    if len({i["tag"] for i in items})!=len(items):raise ValueError("Duplicate window identity")
    if args.validate and not args.tags:raise ValueError("Select held-out tags explicitly")
    jobs=[(root,i["stage"],i["tag"],i["scene"],out,args.case_root) for i in items]
    with ProcessPoolExecutor(max_workers=max(1,args.workers)) as pool:receipts=list(pool.map(run_window,jobs))
    if not args.validate and not args.tags:
        if Counter(r["stage"] for r in receipts)!=Counter(historical=52,d2=6,d4=6):
            raise ValueError("The reference cohort must contain the 52 + 6 + 6 original windows")
    aggregate(out,receipts,args.validate)


if __name__=="__main__":
    main()

"""Run the pinned E1 Sobol/elite programme and rescore its captured joint poses with stationary F2 margins."""
import argparse
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import torch

from evaluate_viewpoint_search import offline_runtime, save, sha

for install in ["/opt/ros/noetic/lib/python3/dist-packages","/usr/lib/python3/dist-packages"]:
    if install not in sys.path:sys.path.append(install)

# Integers are compared exactly; extrema are also checked against the original GPU floats.
COUNTERS=("poses","whole_fov_pairs","proxy_clear_poses","proxy_clear_pairs","tested_clear_poses",
          "full_clearance_rejects","optical_background_rejects")
EXTREMA=("best_whole_fov_on_proxy_clear_m","best_proxy_clearance_reserve_on_whole_fov_m")
WITNESS_TYPE=np.dtype([("pose_id","<i4"),("primitive_id","<i2"),("center_index","<i2",(3,)),
                       ("signed_surface_distance_m","<f8")])


def compare(original,candidate):
    cd={k:int(candidate.get(k,-1))-int(original[k]) for k in COUNTERS}
    ed={k:abs(float(candidate.get(k,10.))-float(original[k])) for k in EXTREMA}
    return dict(count_difference=cd,extremum_difference_m=ed,integer_matches=all(v==0 for v in cd.values()),
                matches_2um=all(v==0 for v in cd.values()) and max(ed.values())<=2e-6,
                exactly_equal_dumped_statistics=all(v==0 for v in (*cd.values(),*ed.values())))


def rank(d):
    return (sum(abs(v) for v in d["count_difference"].values()),sum(d["extremum_difference_m"].values()))


def module_for(root,meta):
    path=root/".runtime_tmp"/meta["tag"]/"baseline/fixed/runtime/src/care_visibility_cdf/scripts/viewpoint_search.py"
    if sha(path)!=meta["deployed_search_sha256"]:raise ValueError("Archived E1 programme SHA does not match")
    spec=importlib.util.spec_from_file_location("frozen_original_e4_search",path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod,path


class Captured:
    """Observe an original microbatch after its original E1 ranks selected the next elites."""
    def __init__(self,solver,meta,module,path):
        self.solve=solver;self.mod=module
        code=solver._solve.__func__.__code__;self.code=code
        self.line=next(i for i,line in enumerate(path.read_text().splitlines(),1)
                       if line.strip().startswith("qualified = (margin >= 2e-6)"))
        if code.co_filename!=str(path):raise ValueError("Wrong source for trace")
        floors=json.loads(Path(meta["f2_envelope_path"]).read_bytes())
        self.speed={k:max(float(meta["f2_configured_unknown_floor_m"]),float(v["margin_m"][0])) for k,v in floors["links"].items()}
        old = json.loads(Path(meta["e1_envelope_path"]).read_bytes())["links"]
        self.occupied={k:max(self.speed[k],row["tracking_inflation_m"],row["p999_m"]+.001,
                             meta["f2_configured_unknown_floor_m"],solver.occupied_margin)
                       for k,row in old.items()}
        self.data=[]
        self.unknown_proven=None
        self.point_proofs=[]
        from compute_fixed_mount_mask import RobotGeometry
        self.double_robot=RobotGeometry(Path(meta["collision_model"]))
        self.center_audit=dict(visible=0,proven_unknown_inside_exact_solid=0,closest_escape=None,by_witness_link=Counter())
        self.results={m:dict(proxy_clear_poses=0,whole_fov_pairs_passing_proxy=0,
                              exact_clearance_pairs=0,finite_source_backed_pairs=0,closest=None,
                              visible_poses_by_primary_blocking_link=Counter(),raw_unknown_penetrating_visible_poses=0,
                              source_proven_unknown_penetrating_visible_poses=0)
                      for m in ("f2_static","zero_unknown")}

    def trace(self,frame,event,arg):
        if frame.f_code is self.code:
            if event=="line" and frame.f_lineno==self.line:
                self.batch(frame.f_locals)
            return self.trace
        return None

    def batch(self,v):
        cuda=lambda x:x.detach().cpu().numpy()
        q=cuda(v["q"]);margin=cuda(v["margin"]);sid=margin.argmax(axis=1)
        visible=margin.max(1)>=2e-6
        links=[self.solve.robot.solids[i]["link"] for i in self.solve.active]
        indices=np.array(self.solve.active)
        state=cuda(v["state"])[:,indices,:];dist=cuda(v["true_sdf"])[:,indices,:]
        ijk=cuda(v["ijk"])[:,indices]
        start=int(v["begin"]);row=np.arange(len(q))
        usable={}
        penetration=(np.where(state==0,dist,np.inf).min(axis=(1,2))<=0.) & visible
        source_unknown = None
        if self.unknown_proven is not None:
            source_unknown=self.unknown_proven[tuple(np.moveaxis(ijk,-1,0))]
            self.verify_penetration(q,margin,visible,dist,ijk,source_unknown,start,indices,v["scene"])
        for name,stats in self.results.items():
            uk=np.array([self.speed[k] if name=="f2_static" else 0. for k in links],np.float32)
            occ=np.array([self.occupied[k] for k in links],np.float32)
            slack=np.where(state==0,dist-uk[None,:,None],
                           np.where(state==2,dist-occ[None,:,None],np.inf))
            flat=slack.reshape(len(q),-1).argmin(1); link,mark=np.unravel_index(flat,slack.shape[1:])
            reserve=slack[row,link,mark];good=reserve>0
            stats["proxy_clear_poses"]+=int(good.sum())
            qualified=(margin>=2e-6)&good[:,None]
            stats["whole_fov_pairs_passing_proxy"]+=int(qualified.sum())
            stats["raw_unknown_penetrating_visible_poses"]+=int(penetration.sum())
            if source_unknown is not None:
                stats["source_proven_unknown_penetrating_visible_poses"]+=int(
                    (np.any(source_unknown & (dist<=-1e-6),axis=(1,2)) & visible).sum())
            stats["visible_poses_by_primary_blocking_link"].update(links[i] for i in link[visible & ~good])
            blocked=np.flatnonzero(visible & ~good)
            if len(blocked):
                j=int(blocked[np.argmax(reserve[blocked])]);li,mi=int(link[j]),int(mark[j])
                source=stats["closest"]
                if source is None or reserve[j]>source["reserve_m"]:
                    cell=tuple(map(int,ijk[j,li,mi]));state_id=int(state[j,li,mi])
                    stats["closest"]=dict(pose_id=start+j,sensor=int(sid[j]),margin_fov_m=float(margin[j,sid[j]]),
                        link=links[li],center_index=cell,center_m=(v["scene"].origin+v["scene"].res*np.array(cell)).tolist(),
                        center_state="UNKNOWN" if state_id==0 else "KNOWN_OCCUPIED",
                        source_proven_unknown=bool(self.unknown_proven[cell]) if self.unknown_proven is not None else None,
                        signed_surface_distance_m=float(dist[j,li,mi]),required_m=float((uk if state_id==0 else occ)[li]),
                        reserve_m=float(reserve[j]),q_rad=q[j].tolist())
            early=np.flatnonzero(qualified.any(1))
            for j in early:
                j=int(j)
                if j not in usable:usable[j]=(cuda(v["parts"][j]),cuda(v["optics"][j]))
                parts,optics=usable[j]
                passing=self.exact_clearance(v["scene"],parts,uk,occ,indices)
                if not passing:continue
                for head in np.flatnonzero(qualified[j]):
                    head=int(head);stats["exact_clearance_pairs"]+=1
                    if self.solve._witness(v["scene"],np.asarray(v["center"]),optics[head],parts,head):
                        stats["finite_source_backed_pairs"]+=1
        self.data.append((q.copy(),margin.copy()))

    def verify_penetration(self,q,margin,visible,dist,ijk,unknown,start,indices,scene):
        # Choose one actual native-forbidden center for each visible pose. Re-evaluate
        # its signed distance in independent float64 FK and exact URDF shapes.
        self.center_audit["visible"]+=int(visible.sum())
        mask=unknown & (dist<0.)
        sel=np.flatnonzero(visible & mask.any(axis=(1,2)))
        if not len(sel):return
        candidates=np.where(mask[sel],dist[sel],np.inf).reshape(len(sel),-1).argmin(1)
        primitive,marker=np.unravel_index(candidates,dist.shape[1:])
        cells=ijk[sel,primitive,marker]
        centers=scene.origin+cells*scene.res
        order=indices[primitive]
        for i in np.unique(order):
            at=np.flatnonzero(order==i);original=sel[at]
            p=self.solve.robot.solids[int(i)];link=p["link"]
            fk=self.double_robot.poses([link],q[original].astype(float))[link] @ p["origin"]
            local=np.einsum("ni,nij->nj",centers[at]-fk[:,:3,3],fk[:,:3,:3])
            signed=self.mod._sdf(p,local)
            inside=signed < -1e-6
            self.center_audit["proven_unknown_inside_exact_solid"]+=int(inside.sum())
            self.center_audit["by_witness_link"][link]+=int(inside.sum())
            if not inside.any():continue
            records=np.empty(int(inside.sum()),dtype=WITNESS_TYPE)
            records["pose_id"]=start+original[inside]
            records["primitive_id"]=int(i)
            records["center_index"]=cells[at[inside]]
            records["signed_surface_distance_m"]=signed[inside]
            self.point_proofs.append(records)
            j=int(np.where(inside,signed,-np.inf).argmax());row=int(original[j])
            previous=self.center_audit["closest_escape"]
            if previous is None or signed[j]>previous["signed_distance_m"]:
                self.center_audit["closest_escape"]=dict(pose_id=start+row,link=link,collision_shape=p["type"],
                    center_index=cells[at[j]].tolist(),center_m=centers[at[j]].tolist(),
                    signed_distance_m=float(signed[j]),q_rad=q[row].tolist(),
                    fov_margin_m=float(margin[row].max()),source_proven_unknown=True)

    def exact_clearance(self,scene,parts,uk,occ,indices):
        for number,i in enumerate(indices):
            p=self.solve.robot.solids[i];T=parts[i];o=T[:3,3]
            extent=self.mod._axis_extent(p,T[:3,:3])
            outside=np.min(np.r_[o-extent-(scene.origin-.5*scene.res),scene.origin+(scene.shape-.5)*scene.res-o-extent])
            if outside<=uk[number]+1e-6:return False
            ids=scene.nearby(o,float(np.linalg.norm(extent))+max(uk[number],occ[number])+.001)
            if len(ids):
                d=self.mod._sdf(p,(scene.points[ids]-o)@T[:3,:3])
                if np.any(d<=np.where(scene.states[ids]==2,occ[number],uk[number])+1e-6):return False
        return True


def run_solver(solver,grid,q,m,observer=None):
    packet=dict(stamp_ns=m["map_stamp_ns"],resolution=m["resolution"],frame="base_link",origin=np.array(m["origin"]),state=grid)
    item=SimpleNamespace(packet=packet,cell=m["cell"],q=np.array(q,np.float32),max_poses=m["original"]["poses"],
                         cancel=threading.Event(),deadline=time.monotonic()+180.)
    if observer:sys.settrace(observer.trace)
    try:
        with torch.inference_mode():outcome=solver._solve(item)
    finally:
        if observer:sys.settrace(None)
    if item.counts["poses"]!=m["original"]["poses"]:
        raise RuntimeError(f"Original E1 replay exited early: {outcome}")
    return item.counts


def run(root,folder,path,device,limit,only_matching=None,label=None):
    label=label or device
    m=json.loads(path.read_bytes());mod,src=module_for(root,m)
    runtime=offline_runtime(m);runtime.device=torch.device(device)
    solver=mod.ViewpointSearch(runtime,m["e1_envelope_path"],original_unknown_m=m["e1_worker_unknown_floor_m"],occupied_margin_m=m["occupied_floor_m"])
    bundle=path.with_suffix(".npz")
    if sha(bundle)!=m["bundle_sha256"]:raise ValueError("Changed list of input hypotheses")
    hypotheses=[]
    with np.load(bundle) as f:grids={k:f[k].copy() for k in f.files}
    allowed=None
    if only_matching:
        previous=json.loads((folder/only_matching/(m["token"]+".json")).read_bytes())
        allowed={(e["grid"],e["q_index"]) for e in previous["hypotheses"] if e["comparison"]["matches_2um"]}
        if not allowed:allowed=None
    q_ids=list(range(len(m["states"])))[::-1]
    for grid_id,grid in grids.items():
        for j in q_ids[:limit or None]:
            if allowed is not None and (grid_id,j) not in allowed:continue
            counts=run_solver(solver,grid,m["states"][j]["q_rad"],m)
            diff=compare(m["original"],counts)
            hypotheses.append(dict(grid=grid_id,q_index=j,source_headers=m["states"][j]["joint_stamps"],counts=counts,comparison=diff))
    applicable=[a for a in hypotheses if a["comparison"]["matches_2um"]]
    if not applicable:
        applicable=[min(hypotheses,key=lambda a:rank(a["comparison"]))]
    rescored=[]
    for i,a in enumerate(applicable):
        observer=Captured(solver,m,mod,src)
        if "center_proofs_sha256" in m:
            proof=folder/"center_proofs"/(m["token"]+".npz")
            if sha(proof)!=m["center_proofs_sha256"]:raise ValueError("Center evidence changed")
            with np.load(proof) as f:observer.unknown_proven=f["unknown_proven"].copy()
        reproduced=run_solver(solver,grids[a["grid"]],m["states"][a["q_index"]]["q_rad"],m,observer)
        if reproduced!=a["counts"]:raise ValueError("Pinned generator not deterministic")
        q=np.vstack([x[0] for x in observer.data]);F=np.vstack([x[1] for x in observer.data])
        dest=folder/label/(m["token"]+f"_{i}.npz");dest.parent.mkdir(parents=True,exist_ok=True)
        witnesses=np.concatenate(observer.point_proofs) if observer.point_proofs else np.empty(0,dtype=WITNESS_TYPE)
        np.savez_compressed(dest,q_rad=q,whole_cell_fov_margin_m=F,
                            independently_verified_unknown_center_witness=witnesses)
        rescored.append(dict(grid=a["grid"],q_index=a["q_index"],float32_q_sha256=hashlib.sha256(q.tobytes()).hexdigest(),
                             solver_numbers_match=a["comparison"]["matches_2um"],poses=q.shape[0],
                             visible_distinct_poses=int((F.max(1)>=2e-6).sum()),full_precision_center_audit=observer.center_audit,counts=observer.results,arrays_sha256=sha(dest)))
    receipt=dict(tag=m["tag"],token=m["token"],device=device,torch=str(torch.__version__),
                 cuda_device_name=torch.cuda.get_device_name(0) if device=="cuda" else None,
                 collision_primitive_links=[p["link"] for p in solver.robot.solids],
                 collision_urdf_sha256=sha(Path(m["collision_model"])),optical_urdf_sha256=sha(Path(m["optical_model"])),
                 source_archive_sha256=m["source_archive_sha256"],original_program_sha256=sha(src),
                 input_receipt_sha256=sha(path),e1_envelope_sha256=sha(Path(m["e1_envelope_path"])),
                 f2_envelope_sha256=sha(Path(m["f2_envelope_path"])),original=m["original"],
                 hypotheses=hypotheses,number_matching=sum(a["comparison"]["matches_2um"] for a in hypotheses),
                 alternatives_exhausted_for_saved_prefix_model=(limit==0 and allowed is None),prior_matching_device=only_matching,rescored=rescored,
                 byte_identity_original_q=False,
                 scope="Identical Sobol/permutation and E1-selected elite code. Missing original IPC inputs forbid a byte-identity claim. F2/zero are evaluated only on the captured E1 rows and never choose proposals or elites.")
    save(folder/label/(m["token"]+".json"),receipt)
    print(device,m["token"],len(hypotheses),receipt["number_matching"],rescored[0]["counts"]["f2_static"]["whole_fov_pairs_passing_proxy"],
          rescored[0]["counts"]["zero_unknown"]["whole_fov_pairs_passing_proxy"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--workspace",type=Path,required=True)
    p.add_argument("--folder",type=Path,required=True);p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--limit-recent-q",type=int,default=0);p.add_argument("--tokens",nargs="*");p.add_argument("--matching-only-from",choices=("cpu","cuda"));p.add_argument("--label")
    a=p.parse_args();torch.set_num_threads(1)
    for f in sorted((a.folder/"inputs").glob("*.json")):
        if not a.tokens or f.stem in a.tokens:run(a.workspace.resolve(),a.folder.resolve(),f,a.device,a.limit_recent_q,a.matching_only_from,a.label)

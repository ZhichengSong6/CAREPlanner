"""Cross-check the two deployed margin implementations and replay native historical starts."""
import argparse
from collections import Counter
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile

import numpy as np

from calibrate_tracking_envelope import MODEL, save_json, sha
from compute_fixed_mount_mask import RobotGeometry
from observation_gain import STUDY, read
from replay_f3_braking_decision import build, inputs
from slow_motion_attribution import archive_case
from slow_motion_solves import trajectories

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src/egocentric_arm_planner/scripts"))
from unified_margin import H, JOINTS, LINKS, UnifiedMargin, UnsupportedSpeed


def property_test(binary, args, model):
    table = UnifiedMargin.load(args[1], args[0], JOINTS)
    queries = []
    rng = np.random.default_rng(617)
    for link in LINKS:
        lever, maximum, _ = table.rows[link]
        j = int(np.argmax(lever))
        digested = []
        for edge in (*table.edges, maximum):
            for speeds in (np.nextafter(edge, 0.), edge, np.nextafter(edge,np.inf)):
                v = np.zeros(7)
                v[j] = speeds / lever[j]
                digested.extend([v, -v])
        for v in [np.zeros(7), *digested, *rng.uniform(-1.,1.,(1000,7))]:
            queries.append((link, v))
    lines = [link + " " + " ".join(map(str,v)) for link,v in queries]
    result = subprocess.run([binary,"lookup",*args],env=model,input="\n".join(lines)+"\n",
                            text=True, capture_output=True, check=True)
    answers = [line for line in result.stdout.splitlines() if line.startswith(("value ","outside"))]
    if len(answers) != len(queries):
        raise ValueError("Incomplete native lookup output")
    counts = Counter()
    for (link,v), native in zip(queries,answers):
        try:
            row = table.at(link,v)
        except UnsupportedSpeed:
            if native != "outside":
                raise ValueError("Native lookup accepted an unsupported speed")
            counts["equal_unsupported"] += 1
            continue
        if native == "outside" or tuple(map(float.fromhex,native.split()[1:])) != tuple(row):
            raise ValueError(("Native/Python lookup mismatch", link, v, row, native))
        counts["bitwise_equal_finite"] += 1
    result = subprocess.run([binary,"property",*args],env=model,text=True,capture_output=True,check=True)
    (row,) = [l for l in result.stdout.splitlines() if l.startswith("property ")]
    valid, attempted, negative, mismatch = map(int,row.split()[1:])
    return dict(cross_language_cases=len(queries), **counts, accepted_random_starts=valid,
                random_poses_attempted=attempted, below_floor_controls_vetoed=negative,
                same_snapshot_start_mismatches=mismatch, stationary_r_m={k:table.at(k,[0.]*7).r_m for k in LINKS})


def replay_window(root, rnd, table, binary, env, tag, owners):
    trace = read(rnd.parent/"612_round6/f3/grid_traces"/(tag+".json"))
    selected = [s["source_event"] for s in trace["stops"] if s["execution_stamp_ns"] in owners]
    if len(selected)!=len(owners):
        raise ValueError("Native owner record missing")
    case, archive, _ = archive_case(root,tag)
    model = case/"baseline/fixed/runtime"/MODEL
    geom = RobotGeometry(model)
    if sha(archive)!=trace["sources"]["archive_sha256"]:
        raise ValueError("Historical Gazebo archive differs")
    with ZipFile(archive) as z:
        paths = trajectories(z,"committed_trajectory")
        grids,states = inputs(z.read("run/geometry_observations.bag"),geom.joints,selected)
    results=[]
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/"snapshot.grid"
        for e in selected:
            owner=e["execution_stamp_ns"]
            cells,shape,origin=grids[e["grid_stamp_ns"],e["grid_seq"]]
            q,v=states[e["joint_stamp_ns"]]
            np.testing.assert_allclose(q,e["used_q"],rtol=3e-15,atol=3e-15)
            np.testing.assert_allclose(v,e["used_dq"],rtol=3e-15,atol=3e-15)
            p.write_bytes(cells.tobytes())
            lines=[" ".join(map(str,[*shape,*origin]))," ".join(map(str,["monitor",0,*q,*v]))]
            for knot in paths[owner]:
                lines.append(" ".join(map(str,["sign",knot[-1]*1e-9,*knot[:14]])))
            result=subprocess.run([binary,"replay",model,table,p],env=env,
                                  input="\n".join(lines)+"\n",text=True,capture_output=True,check=True)
            decisions=[]
            for l in result.stdout.splitlines():
                if l.startswith("decision "):
                    _,which,phase,status,blocker,link,raw,pred,r=l.split()
                    decisions.append(dict(which=which,phase_s=float(phase),status=status,blocker=blocker,
                                          link=link,clearance_lower_m=float(raw) if link!="none" else None,
                                          predicted_stop_lower_m=float(pred) if link!="none" else None,
                                          r_m=float(r) if link!="none" else None))
            if len(decisions)!=len(lines)-1:
                raise ValueError("Incomplete native decisions")
            results.append(dict(owner=owner, original_decision_ns=e["decision_ros_ns"],
                                grid_stamp_ns=e["grid_stamp_ns"],grid_seq=e["grid_seq"],
                                measured_stamp_ns=e["joint_stamp_ns"], max_measured_dq=float(np.max(np.abs(v))),
                                physical_monitor=decisions[0],signed_knots=decisions[1:],
                                necessary_knot_test_passes=all(d["status"]=="pass" for d in decisions[1:])))
    return dict(tag=tag,archive_sha256=sha(archive), records=results,
                scope="Latched physical source, grid and original signed knots. A knot veto proves rejection. "
                      "The deployed verifier additionally encloses every interval; passing the knots alone does not prove issuance.")


def incident_subset(root, table, binary, env):
    from audit_mount_envelope import replay
    from calibrate_tracking_envelope import resolve
    orig = root / STUDY / "612_round5/e1/incident_replay.json"
    history = read(orig)
    _, archive, _, model = resolve(root, "c614d2empty3")
    audit = history["audited_candidate_stamp_ns"]
    owner = history["executed_stamp_ns"]
    if (history["archive_sha256"] != sha(archive)
            or not all(history["reconstructed_unknown_at_stamps"].get(str(n)) for n in (audit, owner))
            or history["urdf_sha256"] != sha(model)):
        raise ValueError("Missing original candidate UNKNOWN evidence")
    with ZipFile(archive) as z:
        path = trajectories(z, "committed_trajectory")[owner]
        submitted = trajectories(z, "audited_candidate_trajectory")[audit]
    if not np.allclose(submitted, path, rtol=0, atol=1e-10):
        raise ValueError("Different signed and reviewed path")
    state=np.ones(replay.SHAPE, np.uint8)
    state.ravel()[history["target_cell_id"]]=0
    lines=[" ".join(map(str,[*state.shape, *replay.LO, replay.RES]))]
    lines.extend(" ".join(map(str,["sign",k[-1]*1e-9,*k[:14]])) for k in path)
    with tempfile.TemporaryDirectory() as tmp:
        f=Path(tmp)/"witness.grid";f.write_bytes(state.tobytes())
        proc=subprocess.run([binary,"replay",model,table,f],input="\n".join(lines)+"\n",
                            env=env,capture_output=True,text=True,check=True)
    veto=[line.split() for line in proc.stdout.splitlines() if line.startswith("decision sign")
          and line.split()[3] in ("tracking_clearance","monitor_infeasible") and line.split()[4]=="unknown"]
    if not veto:
        raise ValueError("Native contract failed to reject the historical UNKNOWN witness")
    return dict(original_audit_ns=audit,owner=owner,source_archive_sha256=sha(archive),
                original_map_proof_sha256=sha(orig),source_record=history["raw_evidence"],
                witness_cell=history["target_cell_id"],first_veto_phase_s=float(veto[0][2]),
                table_sha256=sha(table),native_knots_vetoed=veto,
                scope="The original UNKNOWN witness alone vetoes the reviewed trajectory. Other interior cells "
                      "are given the most permissive state for this necessary test; grid exterior stays UNKNOWN.")


def verify(root, out, table, binary=None):
    rnd = root / STUDY / "612_round7"
    case,_,_ = archive_case(root,"c616f3empty1")
    urdf=case/"baseline/fixed/runtime"/MODEL
    env=dict(os.environ, CARE_TRACKING_ENVELOPE_FILE=str(rnd.parent/"612_round5/e1/tracking_envelope.json"))
    out.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        if binary is None:
            binary, _ = build(root,Path(tmp),Path(__file__).with_name("test_unified_native.cpp"))
        metadata=dict(binary_sha256=sha(binary),table_sha256=sha(table),urdf_sha256=sha(urdf),hard_floor_m=H)
        prop=property_test(binary,[urdf,table],env)
        save_json(out/"unified_property.json",dict(metadata,**prop))
        print(prop,flush=True)
        save_json(out/"c614d2empty3_unified_native.json",incident_subset(root,table,binary,env))
        source=read(rnd.parent/"612_round6/f3/c616f3empty1_stationary_releases.json")
        old = [v["execution_stamp_ns"] for v in source["rows"]]
        for tag,owners in [("c616f3empty1",set(old)),("c616f2rempty2",{26276000000})]:
            replay=replay_window(root,rnd,table,binary,env,tag,owners)
            save_json(out/(tag+"_unified_replay.json"),dict(metadata,**replay))
            print(tag,Counter(r["physical_monitor"]["status"] for r in replay["records"]),sum(
                not r["necessary_knot_test_passes"] for r in replay["records"]),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--envelope",type=Path,required=True)
    p.add_argument("--binary",type=Path)
    a=p.parse_args()
    verify(a.workspace.resolve(),a.output.resolve(),a.envelope.resolve(),a.binary)

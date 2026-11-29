"""Seal real training identities, physical traces and prospective unexposed holdout enrollment."""
import argparse
import hashlib
from pathlib import Path
import time

from brake_start_trials import STUDY,read
from calibrate_tracking_envelope import save_json,sha


def streamed(path):
    digest=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1<<20),b""):
            digest.update(block)
    return digest.hexdigest()


def seal(root,out):
    dst=out/"physical_training_split.json"
    if dst.exists():
        return read(dst)
    old=root/STUDY/"612_round7/g1"
    cohorts=[old/c for c in ("main","external","domain_train","domain_validation")]+[out/"training",out/"training_long"]
    training=[]
    for c in cohorts:
        records=[]
        sessions={}
        for p in sorted((c/"trials").glob("*.json")):
            rec=read(p)
            control=p.with_suffix(".npz")
            if streamed(control)!=rec["raw_npz_sha256"]:
                raise ValueError("Changed trial data: "+str(p))
            sid=rec["session"]
            records.append(dict(index=rec["index"],raw_trial_sha256=sha(p),control_sha256=rec["raw_npz_sha256"],
                                execution_stamp_ns=rec["execution_stamp_ns"],session=sid))
            if sid not in sessions:
                s=c/"sessions"/sid
                provenance=sha(s/"provenance.json")
                if rec["trace_session_provenance_sha256"]!=provenance:
                    raise ValueError("Altered session provenance")
                sessions[sid]=dict(ode_sha256=streamed(s/"physics.bin"),ode_file_bytes=(s/"physics.bin").stat().st_size,
                                   provenance_sha256=provenance,physical_model_sha256=sha(s/"arm_physics.urdf"))
        if len(records)!=len(read(c/"design.json")["rows"]):
            raise ValueError("Incomplete physical training: "+str(c))
        training.append(dict(cohort=c.name,path=str(c),enrollment_sha256=sha(c/"design.json"),records=records,
                             physics_sessions=sessions))
    future={}
    for name in ("independent","independent_long"):
        c=out/name
        if any((c/"trials").glob("*.json")) or any((c/"sessions").glob("*")):
            raise ValueError("Independent cohort already exposed before training seal")
        future[name]=dict(seed=read(c/"design.json")["seed"],design_sha256=sha(c/"design.json"),
                          registered=len(read(c/"design.json")["rows"]),acquired_at_seal=0)
    result=dict(schema="care_h2_source_partition_v1",utc_ns=time.time_ns(),training=training,
               prospective=future,training_total=sum(len(c["records"]) for c in training))
    save_json(dst,result)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--workspace",required=True,type=Path)
    a=p.parse_args();root=a.workspace.resolve();out=root/STUDY/"612_round8/h2"
    result=seal(root,out);print(result["training_total"],result["prospective"],sha(out/"physical_training_split.json"))

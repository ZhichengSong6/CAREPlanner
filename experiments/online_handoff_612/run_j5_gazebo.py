"""Collect the registered private J5 training or holdout, retaining source and failed starts."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from brake_start_trials import read
from calibrate_tracking_envelope import save_json
from j5_gazebo_calibration import check_collect,command_match,directory,W


def collect(root,cohort,limit):
    out=directory(root)
    check_collect(root,out,cohort)
    # One controller/receipt join before spending the rest of the cohort.
    # The initial attempt is part of its registered cohort. Never erase or redraw it.
    records=out/cohort/"trials"
    active=sorted(records.glob("*.json"))
    def batch(n):
        sess=out/cohort/"sessions"
        attempt=1+len(list(sess.glob("*"))) if sess.exists() else 1
        args=[sys.executable,"-B",str(W/"scripts/calibrate_brake_and_start.py"),"collect","--workspace",str(root),
              "--output",str(out),"--cohort",cohort,"--attempt",str(attempt)]
        if n is not None:args.extend(["--limit",str(n)])
        before=sorted(f.name for f in records.glob("*.json"))
        started=time.time_ns()
        ret=subprocess.run(args,env=dict(os.environ,OPENBLAS_NUM_THREADS="1"))
        after=sorted(f.name for f in records.glob("*.json"))
        evidence=dict(registered_sha256=read(out/"registered.json")["design_sha256"][cohort],
                      cohort=cohort,session_attempt=attempt,requested_count=n,start_wall_ns=started,
                      end_wall_ns=time.time_ns(),return_code=ret.returncode,before=before,
                      newly_completed=sorted(set(after)-set(before)),
                      session_dirs=sorted(p.name for p in sess.glob("*") if p.is_dir()),
                      resume_rule="Retry only the outstanding registered identities; previous physics, stderr, logs and records are kept.")
        save_json(out/cohort/"attempts"/(str(started)+".json"),evidence)
        if ret.returncode:
            raise RuntimeError("Physical collection stopped; inspect retained attempt "+str(started))
    if not active:
        batch(1)
        active=sorted(records.glob("*.json"))
    receipt_path=out/cohort/"first_actual_receipt.json"
    original=records/("%04d.json"%read(receipt_path)["index"]) if receipt_path.exists() else active[0]
    r=read(original)
    with np.load(original.with_suffix(".npz")) as controls: receipt=command_match(r,controls)
    save_json(receipt_path,dict(index=r["index"],owner=r["execution_stamp_ns"],**receipt))
    if not receipt["qualified"]:
        raise RuntimeError("First registered stop lacks a matched actuator and tracker curve: "+str(receipt))
    if limit is None:batch(None)
    elif limit>len(active):batch(limit-len(active))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace",required=True,type=Path);p.add_argument("--cohort",choices=["main","independent"],required=True)
    p.add_argument("--limit",type=int,help="maximum total registered records after this invocation")
    a=p.parse_args();collect(a.workspace.resolve(),a.cohort,a.limit)

"""Evaluate iteration budgets on the archived exact hard-QP matrices."""

import argparse
import csv
import json
from pathlib import Path
import subprocess
import time

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, vstack

from run_round8_regression import STUDY, digest, save


def feasibility(problem):
    def matrix(name):
        values=np.asarray(problem[name]["coo"]).reshape(-1,3)
        return coo_matrix((values[:,2],(values[:,0].astype(int),values[:,1].astype(int))),
                          shape=tuple(problem[name]["shape"])).tocsr()
    g=matrix("G")
    high=np.asarray(problem["h_u"],float)
    low=np.asarray(problem["h_l"],float)
    # PIQP treats large sentinel magnitudes as unbounded.
    have_high=np.isfinite(high)&(high<1e20)
    have_low=np.isfinite(low)&(low>-1e20)
    bounds=[(a if np.isfinite(a) and a>-1e20 else None,
             b if np.isfinite(b) and b<1e20 else None)
            for a,b in zip(map(float,problem["x_l"]),map(float,problem["x_u"]))]
    result=linprog(np.zeros(g.shape[1]),A_ub=vstack((g[have_high],-g[have_low])),
                   b_ub=np.r_[high[have_high],-low[have_low]],
                   A_eq=matrix("A"),b_eq=problem["b"],bounds=bounds,method="highs")
    return dict(status=int(result.status),success=bool(result.success),message=result.message)


def replay(workspace, binary, out):
    directory=workspace/STUDY/"612_round11/c5r"
    cases=list(csv.DictReader((directory/"registered_windows.csv").open()))
    report=[]
    for run in cases:
        tag=run["tag"]
        r=workspace/".runtime_tmp"/tag/"baseline/fixed/runtime"
        for path in sorted(r.glob("outputs/c5_5_vbc_gcdf_regime/*live_"+tag+"/qp_normal_*_first.json")):
            problem=json.loads(path.read_bytes())
            if "max iterations" not in problem["status"].lower():
                continue
            trials=[]
            for multiple in (1,2,4):
                configured=problem["max_iter"]*multiple
                start=time.monotonic()
                output=subprocess.run([str(binary)],input=json.dumps(dict(problem,max_iter=configured)),
                                      text=True,capture_output=True,check=True,timeout=10)
                answer=json.loads(output.stdout)
                answer.pop("x",None)
                trials.append(dict(answer,max_iter=configured,wall_s=time.monotonic()-start))
            report.append(dict(tag=tag,name=path.name,input_sha256=digest(path),
                               variables=problem["P"]["shape"][0],equalities=problem["A"]["shape"][0],
                               inequalities=problem["G"]["shape"][0],trials=trials,
                               hard_linear_feasibility=feasibility(problem)))
    save(out,dict(archived_windows=len(cases),replayed_exact_matrices=len(report),reports=report,
                  scope="The archive retained at most one hard QP per ownership class per window. These trials test iteration budgets, independently of final safety review."))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("workspace","binary","output"):
        cli.add_argument(name,type=Path)
    args=cli.parse_args()
    replay(args.workspace,args.binary,args.output)

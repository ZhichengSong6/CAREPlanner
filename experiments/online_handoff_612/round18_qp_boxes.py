"""Cheap sufficient hard-QP contradiction witnesses; no heuristic IIS attribution."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from round13_qp_conflicts import matrix
from round17_qp_report import family
from round18_protocol import stage
from run_round8_regression import load,save,digest

def run(root,tag):
 out=stage(root)/'ta_qp'/tag;out.mkdir(parents=True,exist_ok=True);rows=[]
 rt=root/'.runtime_tmp'/tag/'baseline/fixed/runtime/outputs/c5_5_vbc_gcdf_regime'
 for file in sorted(rt.glob('*/qp_conflict_*.json')):
  p=load(file);g=matrix(p['G']);xl=np.array(p['x_l'],float);xu=np.array(p['x_u'],float);hu=np.array(p['h_u'],float);hl=np.array(p['h_l'],float);proof=[]
  for i in range(g.shape[0]):
   row=g.getrow(i);coef=row.data;idx=row.indices;lower=np.where(coef>=0,xl[idx],xu[idx]);upper=np.where(coef>=0,xu[idx],xl[idx]);mn=coef@lower;mx=coef@upper
   side='upper' if np.isfinite(hu[i]) and mn>hu[i]+1e-8 else 'lower' if np.isfinite(hl[i]) and mx<hl[i]-1e-8 else None
   if side is None:continue
   source=dict(kind='row',index=i,side=side,cdf=next((x for x in p['cdf_rows'] if x['matrix_row']==i),None));f=family(source,p)
   r=dict(row=i,family=f,side=side,minimum_from_variable_bounds=float(mn),maximum_from_variable_bounds=float(mx),lower=float(hl[i]),upper=float(hu[i]),coefficients=list(zip(idx.tolist(),coef.tolist())))
   if f=='unified_material_speed' and side=='upper':
    start=p['row_layout']['joint_limit_end'];K=p['A']['shape'][0]//7
    for k in range(K):
     first=start+21*k+14*max(0,k-1)
     l=i-first-14
     if 0<=l<7:r.update(knot=k,link=('link1','link2','link3','link4','wrist_link1','wrist_link2','wrist_link3')[l]);break
   proof.append(r)
  report=dict(query_stamp_ns=p['query_stamp_ns'],source_sha256=digest(file),source=str(file),infeasible=bool(proof),
   proof_kind='Scalar row cannot intersect its finite variable boxes' if proof else 'No scalar-box certificate; not claimed feasible',
   families=sorted({r['family'] for r in proof}),conflicts=proof,initial_q=p['initial_q'],initial_velocity=p['initial_velocity'],native_status=p['status'])
  save(out/(file.stem+'.json'),report);rows.append(report)
 queries=defaultdict(list)
 for r in rows:queries[r['query_stamp_ns']].append(r)
 summary=dict(tag=tag,retained_failure_matrices=len(rows),infeasible=sum(r['infeasible'] for r in rows),not_proven=sum(not r['infeasible'] for r in rows),
  families=dict(Counter(f for r in rows for f in r['families'])),per_query={str(k):dict(matrix_count=len(v),infeasible=sum(r['infeasible'] for r in v),families=sorted({f for r in v for f in r['families']})) for k,v in queries.items()})
 save(out/'summary.json',summary);print(tag,summary['infeasible'],'/',len(rows),summary['families'],flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);p.add_argument('tag');a=p.parse_args();run(a.workspace,a.tag)

"""Exact feasibility and deletion-minimal conflicting families of retained QPs."""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import eye,vstack
from round13_qp_conflicts import matrix
from round17_qp_report import family
from round20_protocol import stage
from run_round8_regression import load,save,digest

def analyze(file):
 p=load(file);g=matrix(p['G']);a=matrix(p['A']);n=g.shape[1];nq=a.shape[0];zstart=n-nq
 blocks=[];bounds=[];identities=[];cdf={r['matrix_row']:r for r in p['cdf_rows']}
 for kind,mat,lower,upper in [('row',g,p['h_l'],p['h_u']),('equality',a,p['b'],p['b']),('box',eye(n,format='csr'),p['x_l'],p['x_u'])]:
  for side,values,sign in [('lower',lower,-1),('upper',upper,1)]:
   vals=np.array(values,float);valid=np.isfinite(vals)&(abs(vals)<1e20);ids=np.flatnonzero(valid);blocks.append(sign*mat[valid]);bounds.extend((sign*vals[valid]).tolist())
   for i in ids:
    row=dict(kind=kind,index=int(i),side=side,cdf=cdf.get(int(i)) if kind=='row' else None);f=family(row,p)
    if kind=='box' and 2*nq<=i<zstart:f='cdf_or_repair_slack_box'
    if kind=='box' and 2*nq-7<=i<2*nq and p['x_l'][i]==p['x_u'][i]==0:f='terminal_zero_velocity_box'
    if kind=='row' and p['row_layout']['acceleration_end']-7<=i<p['row_layout']['acceleration_end']:f='terminal_acceleration'
    row['family']=f;identities.append(row)
 c=vstack(blocks).tocsr();h=np.array(bounds);names=sorted({r['family'] for r in identities});labels=np.array([r['family'] for r in identities])
 def solve(selected):
  ids=np.flatnonzero(np.isin(labels,selected));result=linprog(np.zeros(n),A_ub=c[ids],b_ub=h[ids],bounds=[(None,None)]*n,method='highs')
  if result.status not in (0,2):raise RuntimeError(result.message)
  return result
 full=solve(names);record=dict(source=str(file),source_sha256=digest(file),query_stamp_ns=p['query_stamp_ns'],native_status=p['status'],feasible=full.success,
  method='Zero-objective linear feasibility of all native equalities, inequalities and finite variable boxes. No QP cost or native constraints changed.',initial_q=p['initial_q'],initial_velocity=p['initial_velocity'])
 if full.success:
  violation=float(np.maximum(c@full.x-h,0).max());record.update(feasible_witness_max_linear_violation=violation,families=[])
 else:
  retained=names.copy()
  for name in names:
   trial=[x for x in retained if x!=name]
   if solve(trial).status==2:retained=trial
  verified=all(solve([x for x in retained if x!=name]).success for name in retained)
  record.update(families=retained,family_deletion_minimal=verified,
   constraint_identity_subset=[r for r in identities if r['family'] in retained],
   scope='Deletion-minimal family set; not a claim of a unique scalar-row IIS. Each removed-family feasibility check is independently reproduced.')
 return record

def run(root,tag):
 out=stage(root)/'lv3/qp_family_iis'/tag;out.mkdir(parents=True,exist_ok=True);rows=[]
 runtime=root/'.runtime_tmp'/tag/'baseline/fixed/runtime/outputs/c5_5_vbc_gcdf_regime'
 for file in sorted(runtime.glob('*/qp_conflict_*.json')):
  dest=out/(file.stem+'.json')
  row=load(dest) if dest.exists() else analyze(file);save(dest,row);rows.append(row)
  print(tag,file.stem,'feasible',row['feasible'],'family-IIS',row.get('families'),flush=True)
 save(out/'summary.json',dict(tag=tag,matrices=len(rows),feasible=sum(r['feasible'] for r in rows),infeasible=sum(not r['feasible'] for r in rows),
  family_counts=dict(Counter(f for r in rows for f in r.get('families',[]))),rows=rows))

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);p.add_argument('tags',nargs='+');a=p.parse_args()
 for tag in a.tags:run(a.workspace,tag)

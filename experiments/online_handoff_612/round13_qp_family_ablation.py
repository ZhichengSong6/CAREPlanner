"""Offline constraint-family ablation on the four preserved QPs; never enables relaxed motion."""
import sys,json
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import vstack
r=Path(sys.argv[1])
from round13_qp_conflicts import matrix
p=r/'outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff/612_round13'
reports=[]
for q in json.loads((p/'qp_conflicts.json').read_text()):
 d=json.loads(Path(q['source']).read_text());g,a=matrix(d['G']),matrix(d['A']);n=g.shape[1]
 aux=n-a.shape[0]
 caps=[i for i in range(g.shape[0]) if g.getrow(i).nnz and (g.getrow(i).indices>=aux).all() and (g.getrow(i).data>0).all()]
 unknown=[row['matrix_row'] for row in d['cdf_rows'] if row['source']!=1]
 cdf=[row['matrix_row'] for row in d['cdf_rows']]
 entry=dict(tag=q['tag'],all_material_speed_cap_rows=len(caps),unknown_rows=len(unknown),all_cdf_rows=len(cdf),ablations=[])
 for name,drop in [('none',[]),('material_speed_caps',caps),('all_CDF',cdf),('caps_and_all_CDF',caps+cdf)]:
  mask=np.ones(g.shape[0],dtype=bool);mask[drop]=False
  up=np.asarray(d['h_u'])[mask];lo=np.asarray(d['h_l'])[mask];gm=g[mask]
  iu=abs(up)<1e20;il=abs(lo)<1e20
  box=[(None if l < -1e20 else l,None if u>1e20 else u) for l,u in zip(d['x_l'],d['x_u'])]
  res=linprog(np.zeros(n),A_ub=vstack([gm[iu],-gm[il]]),b_ub=np.r_[up[iu],-lo[il]],A_eq=a,b_eq=d['b'],bounds=box,method='highs')
  entry['ablations'].append(dict(removed_family=name,feasible=bool(res.success),status=res.status))
 reports.append(entry);print(entry,flush=True)
(p/'qp_family_ablation.json').write_text(json.dumps(reports,indent=2)+'\n')

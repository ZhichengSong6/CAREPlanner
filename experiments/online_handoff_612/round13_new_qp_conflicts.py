"""Classify the retained first-failure matrices from completed Round 13 windows."""
import sys,json
from pathlib import Path
r=Path(sys.argv[1])
from round13_qp_conflicts import conflicts
p=r/'outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff/612_round13';result=[]
for group in ['c','route_diagnostic']:
 for history in sorted((p/group/'attempts').glob('*.json')):
  done=[row for row in json.loads(history.read_text()) if row.get('rtf')]
  if not done:continue
  tag=done[-1]['tag'];folder=r/'.runtime_tmp'/tag/'baseline/fixed/runtime/outputs/c5_5_vbc_gcdf_regime'
  for f in sorted(folder.glob('*/qp_*_first.json')):
   data=json.loads(f.read_text());row=dict(tag=tag,source=str(f),recorded_solver_status=data.get('status'),**conflicts(data))
   result.append(row);(p/'new_qp_conflicts.json').write_text(json.dumps(result,indent=2)+'\n')
   print(tag,f.name,row['recorded_solver_status'],row['feasible'],[v['family'] for v in row['conflicts']],flush=True)

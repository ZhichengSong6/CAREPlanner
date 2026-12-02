"""Prospectively register conditional uniform-prior diagnostics with identical loaded code."""
import argparse
from pathlib import Path
import numpy as np
import yaml,json
import round18_final_windows as windows
from round18_protocol import stage
from run_round8_regression import load,save,immutable

base_prepare=windows.prepare

def prepare(root):
 base=base_prepare(root);out=stage(root);d=load(out/'p2/uniform_dstar.json');mm=int(d['d_mm'])
 with np.load(out/'p2'/('Pd%03d_prior.npz'%mm)) as z:cells=np.flatnonzero(z['prior']).tolist()
 file=out/'p2/uniform_dstar_prior.json';save(file,dict(grid_cells=38*38*23,resolution_m=.05,cells=cells,source='Finite-roadmap serial h/r0 witness, diagnostic only',d_mm=mm))
 # Use a broad geometric bootstrap ONLY as a generator, then the existing
 # subset-only native filter must reduce it to the exact preregistered Pd set
 # before it is published. This does not bypass native subset verification.
 reference=root/'.runtime_tmp/c628ewlv0014e1retry1/baseline/fixed/runtime/src/care_confidence_map/config/round12_diagnostic_prior.yaml'
 settings=yaml.safe_load(reference.read_text());radii=settings['current_body_prior']['link_inflation_radius']
 settings['current_body_prior']['link_inflation_radius']={k:.35 for k in radii}
 config=out/'p2/uniform_bootstrap_generator.yaml';config.write_text(yaml.safe_dump(settings))
 template=load(base/'preregistration.json')['rows'][-1];folder=out/'windows_uniform_final';rows=[]
 for group,count in [('SMOKEPD',1),('PD',3)]:
  for repeat in range(1,count+1):
   row=dict(template,series='windows_uniform_final',group=group,repeat=repeat,matched_prior_file=str(file),near_guard=True,liveness_fix=True,
      window_sim_s=20. if group.startswith('SMOKE') else 120.)
   row['matched_baseline_flags']=dict(template['matched_baseline_flags'],CARE_TOF_NEAR_GUARD='true',CONFIDENCE_MAP_CONFIG_FILE=str(config),CARE_INITIAL_LINK_CLEARANCE_M=json.dumps(settings['current_body_prior']['link_inflation_radius']))
   if group.startswith('SMOKE'):row['smoke_sim_s']=20.
   rows.append(row)
 immutable(folder/'preregistration.json',dict(rows=rows,trigger='P2 serial found a tested dstar; no change to mainline291prior/table/acceleration',d_mm=mm,prior_cells=len(cells)))
 return folder

def execute(root,group,repeat):
 windows.prepare=prepare;return windows.execute(root,group,repeat)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);p.add_argument('--group',choices=['SMOKEPD','PD'],required=True);p.add_argument('--repeat',type=int,default=1);a=p.parse_args();execute(a.workspace,a.group,a.repeat)

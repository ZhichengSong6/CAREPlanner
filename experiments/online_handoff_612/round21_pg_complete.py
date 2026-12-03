"""Seal explicit-margin PG results and native frozen diagnostic prior inputs."""
import argparse
from pathlib import Path
import numpy as np,yaml
from round21_protocol import stage
from run_round8_regression import STUDY,load,save

def run(root):
 out=stage(root);folder=out/'pg';star=load(folder/'old/PG_star.json');runs=load(folder/'old/greedy.json');assert len(runs)==2
 # Positive serial certificates must still satisfy the final node after the
 # last guarded observation has had an opportunity to add OCCUPIED cells.
 from round21_pg import setup
 _,_,pool,_,_,_=setup(root,'old');checks=[]
 for f in (out/'p2/uniform_paths').glob('PG_old_*_*/result.json'):
  r=load(f)
  if not r['arrived']:continue
  mode=r['mode'];bits=pool['hard' if mode=='h' else 'reserve']
  with np.load(f.parent/'path.npz') as z:
   from round14_bootstrap import packed
   okay=not np.any(bits[int(z['source_indices'][-1])]&~packed(z['known'][-1]))
  if not okay:raise ValueError('Final serial certificate invalid '+str(f))
  checks.append(str(f))
 ids=set(star['ids']);save(folder/'PG_star_native_prior.json',dict(cells=sorted(ids),count=len(ids),table='old diagnostic r0',mainline_assumption_changed=False))
 cfg=yaml.safe_load((root/STUDY/'612_round18/p2/uniform_bootstrap_generator.yaml').read_text());cfg['current_body_prior']['link_inflation_radius']=star['radii_m'];(folder/'PG_star_native_config.yaml').write_text(yaml.safe_dump(cfg))
 coverage=[]
 for roundno,prefix in ((19,'c629exg014e'),(20,'c630sxd014e')):
  for i in (1,2,3):
   tag=prefix+str(i);x=load(root/STUDY/('612_round'+str(roundno))/'xf/dependencies'/tag/'result.json');dependent=[r for r in x['cells'] if r['extra291'] and r['dependent']]
   outside=[dict(cell=r['cell'],link=r['first_link'],first_use_ns=r['first_use_ns'],sensor_free_ns=r['sensor_free_ns']) for r in dependent if r['cell'] not in ids]
   coverage.append(dict(tag=tag,total_dependencies=len(dependent),covered=len(dependent)-len(outside),uncovered=outside,source_margin='Published old-table r0 dependency definition; no claim these are R1 dependency sets'))
 save(folder/'coverage.json',coverage)
 stop=load(folder/'R1/stop.json')
 save(folder/'offline_complete.json',dict(completed=True,old_diagnostic_star=star,R1_item_stopped=stop,positive_serial_final_node_checks=len(checks),old_margin_scope='Historical P2 comparison r0. Explicitly not an R1-qualified startup assumption. Frozen XDg only uses frozen margins. Mainline R1 and291-cell prior unchanged.',coverage=coverage))
 print('PG complete',len(ids),'cells','runs',[r['cells'] for r in runs],'uncovered',[len(r['uncovered']) for r in coverage],flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);run(p.parse_args().root)

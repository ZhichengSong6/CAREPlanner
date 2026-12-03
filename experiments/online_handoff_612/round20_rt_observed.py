"""Post-freeze descriptive maxima, explicitly never used to fit R2."""
import argparse,copy
from pathlib import Path
from round20_protocol import stage
from run_round8_regression import STUDY,load,save

def run(root):
 out=stage(root);d=load(out/'rt/decomposition.json');best={};counts={}
 paths=list((root/STUDY/'612_round19/r1/features').glob('*/*.json'))+list((out/'r1/features').glob('*/*.json'))
 for file in paths:
  f=load(file)
  if not f.get('valid'):continue
  counts[f['pool']]=counts.get(f['pool'],0)+1
  for x in f['role_cells']:
   key=(x['link'],x['bin']);value=x['observed_material_lower_m']
   if key not in best or value>best[key]['observed_material_lower_m']:
    best[key]=dict(x,pool=f['pool'],trial=f['index'],feature=str(file))
 model=load(out/'r2/brake_start_envelope.json');nodes=model['speed_upper_mps'];rows=[]
 for r in d['rows']:
  a=best.get((r['link'],nodes.index(r['node_mps'])));row=copy.deepcopy(r)
  row['a_all_current_observed_sample_max_lower_m']=None if a is None else a['observed_material_lower_m']
  row['a_all_current_witness']=a;rows.append(row)
 save(out/'rt/postfreeze_descriptive_maxima.json',dict(rows=rows,pool_counts=counts,
  R2_table_modified=False,scope='Descriptive report including fresh verification, never fed back into frozen R2. Recorded point maximum is a lower bound on continuous-body supremum; enclosing upper remains separate.'))
 print('RT descriptive pools',counts,flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);run(p.parse_args().workspace)

"""Do not call a one-shot near-guard projection a closed negative result."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from round17_closure import source_inputs
from round18_protocol import stage
from run_round8_regression import load,save

def run(root):
 out=stage(root)/'p2';model,variants,pool=source_inputs(root);q=pool['q'].copy();rows=[]
 for file in sorted((out/'uniform_batch').glob('*/result.json')):
  r=load(file)
  if r['arrived']:continue
  with np.load(file.parent/'closure.npz') as z:known=z['known'].copy();occ=z['occupied'].copy();indices=np.flatnonzero(z['reached'])
  gained=np.zeros(len(known),bool);occupied=np.zeros_like(gained)
  def one(i):return model.observe(q[i],known.astype(np.uint8))
  with ThreadPoolExecutor(4) as executor:
   for f,o,c in executor.map(one,indices):gained|=f&~known&~occ;occupied|=o&~occ
  rows.append(dict(variant=r['variant'],mode=r['distance'],reprojected=int(len(indices)),new_free=int(gained.sum()),new_occupied=int(occupied.sum()),closed=not gained.any() and not occupied.any()))
  save(out/'uniform_guard_fixedpoint.json',rows);print(rows[-1],flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);run(p.parse_args().workspace)

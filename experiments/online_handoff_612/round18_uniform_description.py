"""Describe a diagnostic uniform prior without silently expanding the mainline."""
import argparse
from pathlib import Path
import numpy as np
from round17_closure import source_inputs
from round18_protocol import stage
from run_round8_regression import load,save

def run(root):
 out=stage(root)/'p2';d=load(out/'uniform_dstar.json');mm=d['d_mm'];model,variants,pool=source_inputs(root)
 with np.load(out/('Pd%03d_prior.npz'%mm)) as z:prior=z['prior'].copy()
 with np.load(out/'uniform_distance.npz') as z:points=z['points'].copy()
 ids=np.flatnonzero(prior&~variants['P291']);xyz=points[ids];known=variants['P291'].copy();occupied=np.zeros(len(known),bool)
 for _ in range(15):
  free,occ,_=model.observe(model.q0,known.astype(np.uint8));occupied|=occ;new=(known|free)&~occupied
  if np.array_equal(new,known):break
  known=new
 visible=known[ids];visual,heads=model.opt.frames(model.q0);blind=np.zeros(len(ids),bool);occluded=blind.copy();fov_any=blind.copy();ranged=blind.copy()
 xy=model.opt.pixels.copy();h=np.tan(model.opt.optics['hfov_rad']/2);v=h*model.opt.optics['height']/model.opt.optics['width']
 for head in heads[0]:
  local=(xyz-head[:3,3])@head[:3,:3];depth=local[:,2];in_fov=(depth>0)&(abs(local[:,0])<=depth*h)&(abs(local[:,1])<=depth*v)
  fov_any|=in_fov;blind|=in_fov&(depth<.15);legal=in_fov&(depth>=.15)&(depth<.75);ranged|=legal
  pixels=local[:,:2]/np.where(abs(depth[:,None])>1e-9,depth[:,None],1.)
  model.opt.pixels=np.ascontiguousarray(pixels);z,obj,classes=model.opt.rays(visual[0],head)
  occluded|=legal&(classes==2)&(z<depth-1e-6)
 model.opt.pixels=xy
 # Visibility reasons describe centre-rays, not a false proof about every
 # discrete pixel/chord. Native stride8 FREE coverage is listed separately.
 categories={};categories['already_proved_at_q_start']=visible
 categories['blind_range']=~visible&blind
 categories['self_occluded']=~visible&~blind&occluded
 categories['outside_all_fov_or_range']=~visible&~blind&~occluded&~ranged
 categories['discrete_pixel_chord_or_guard']=~visible&~blind&~occluded&ranged
 result=dict(d_mm=mm,prior_cells=int(prior.sum()),added_cells=len(ids),bounds_added_m=dict(min=xyz.min(axis=0).tolist(),max=xyz.max(axis=0).tolist()),
  category_counts={k:int(v.sum()) for k,v in categories.items()},overlapping_geometric_counts=dict(in_blind_cone=int(blind.sum()),self_occluded_centre_ray=int(occluded.sum()),in_any_fov=int(fov_any.sum())),
  operation_assumption='At startup, externally confirm no foreign object within%.1fcm of the moving-link surfaces in the initial pose; this is a diagnostic discrete-grid assumption only.'%(mm/10),
  geometry_scope='Centre-ray classification, optical axial minimum0.15m; outside includes far range. Actual stride8/25mm native q_start proof is measured separately.',
  paths={mode:load(out/'uniform_paths'/('Pd%03d_'%mm+mode)/'result.json') for mode in ('h','r0')})
 np.savez_compressed(out/'uniform_dstar_region.npz',ids=ids,points=xyz,**categories);save(out/'uniform_dstar_description.json',result)
 print(mm,'mm',result['bounds_added_m'],result['category_counts'],flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);run(p.parse_args().workspace)

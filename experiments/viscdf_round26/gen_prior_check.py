"""Requested25mm cubes plus the actual native50mm prior-cell volumes.

Both are reported. A native prior/obstacle intersection cannot be accepted just
because the smaller diagnostic cube misses it. No mapper parameter is changed.
"""
import numpy as np
from round25_common import *

def prior_ids():
    big=json.loads((STUDY/'612_round14/matched_prior_1227.json').read_text());star=json.loads((R24/'PGb_TB2_all_links/result.json').read_text())['PG_star']
    small=json.loads((R24/'PGb_TB2_all_links/priors/TB2_alpha0.5.json').read_text())
    return {'1227':big['cells'],'861':star['ids'],'703':small['ids']}

def centers(ids):
    return np.column_stack(np.unravel_index(ids,(38,38,23)))*.05+[-.95,-.95,0.]

def overlap(boxes,ids,width):
    c=centers(ids);boxes=np.asarray(boxes,float).reshape(-1,6)
    if not len(boxes):return dict(overlap_cells=0,min_distance_m=None)
    gap=abs(c[:,None,:]-boxes[None,:,:3])-(width/2+boxes[None,:,3:]/2)
    hit=np.all(gap<=1e-12,axis=2).any(axis=1);distance=np.linalg.norm(np.maximum(gap,0.),axis=2)
    return dict(overlap_cells=int(hit.sum()),min_distance_m=float(distance.min()),overlap_ids=np.asarray(ids)[hit].tolist())

def voxel_boxes(boxes,width=.025):
    # Each native50mm center has eight25mm children. Snap box surfaces to the
    # union of all closed child cubes intersecting the original closed box.
    origin=np.array([-.975,-.975,-.025]);boxes=np.asarray(boxes,float).reshape(-1,6)
    lo=boxes[:,:3]-boxes[:,3:]/2;hi=boxes[:,:3]+boxes[:,3:]/2
    a=np.ceil((lo-origin)/width-1e-12)-1;b=np.floor((hi-origin)/width+1e-12)
    vmin=origin+a*width;vmax=origin+(b+1)*width
    return np.c_[(vmin+vmax)/2,vmax-vmin]

def run():
    design=json.loads((R24/'GEN/manifest.json').read_text());ids=prior_ids();rows=[]
    for scene in design['scenes']:
        boxes=np.array([b['center_m']+b['size_m']for b in scene['obstacles']]);row=dict(index=scene['index'],seed=scene['seed'],case=scene['case'],category=scene['category'],split=scene['split'],scene_sha256=scene['scene_sha256'],
              requested25mm={k:overlap(boxes,v,.025)for k,v in ids.items()},native50mm={k:overlap(boxes,v,.05)for k,v in ids.items()},voxelized_boxes=voxel_boxes(boxes).tolist())
        rows.append(row)
    save(OUT/'GEN/v0_prior_checks.json',dict(rows=rows,native_prior_resolution_m=.05,requested_diagnostic_cube_m=.025,
         actual_native_source=str(STUDY/'612_round14/matched_prior_1227.json'),actual_native_source_sha256=sha(STUDY/'612_round14/matched_prior_1227.json'),
         decision='v1 required if any requested25mm OR actual native50mm overlap, or voxel feasibility fails. V1 must avoid both.',
         voxel_origin_m=[-.975,-.975,-.025],voxel_width_m=.025,
         voxel_union='An axis-aligned box intersects a rectangular block of aligned25mm cells. The represented snapped box is exactly the union of those occupied cells, not a mesh approximation. Closed boundary touching is occupied.'))
    for key in ('requested25mm','native50mm'):print(key,'1227 overlap scenes',sum(r[key]['1227']['overlap_cells']>0 for r in rows),flush=True)

if __name__=='__main__':run()

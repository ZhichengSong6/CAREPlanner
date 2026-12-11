"""Replay retained geometric ray segments; deployment and mapper stay unchanged."""
import collections
import math
import time

import numpy as np

from common33 import OUT, R32, ROOT, STUDY, read, save, sha
from cube_inputs32 import load_mask22, source_world

ORIGIN = np.array([-.95,-.95,0.])
SHAPE = np.array([38,38,23])
LOW = ORIGIN-.025
HIGH = LOW+SHAPE*.05
SOURCE_TAG = 'c642f24g39026e1'
TOPIC = '/care_planner/perception/tof_ray_observations'
TRAINING = ROOT/'src/care_visibility_cdf/data/visibility_yiming_style_grid30_q20000_k500_fovonly.npz'
PRIOR = STUDY/'612_round14/matched_prior_1227.json'
MASK = STUDY/'612_round11/b/phase_e_fixed_mount_voxels.json'


def indices(points,width):
    shape=np.rint((HIGH-LOW)/width).astype(int)
    x=(points-(LOW+width/2))/width
    out=(np.sign(x)*np.floor(abs(x)+.5)).astype(int)
    return set(map(tuple,out[((out>=0)&(out<shape)).all(axis=1)]))


def traversed(start, direction, near, far, width):
    depth=[near,far]
    for axis,v in enumerate(direction):
        if abs(v)<1e-15:
            continue
        n=int(round((HIGH[axis]-LOW[axis])/width))
        between=(LOW[axis]+np.arange(n+1)*width-start[axis])/v
        depth.extend(between[(between>near)&(between<far)])
    d=np.unique(depth)
    mids=(d[:-1]+d[1:])/2
    return indices(start+mids[:,None]*direction,width)


def compare_rays():
    import rosbag
    folder=ROOT/'.runtime_tmp'/SOURCE_TAG
    bag=next(folder.rglob('geometry_observations.bag'))
    modes=[(.05,.025),(.025,.025),(.025,.0125)]
    values={mode:collections.Counter(rays=0,cell_ray_traversals=0,omissions=0) for mode in modes}
    duration={mode:[] for mode in modes}
    rng=np.random.default_rng(2026121133)
    frames=0
    with rosbag.Bag(str(bag)) as data:
        for i,(_,msg,_) in enumerate(data.read_messages(topics=[TOPIC])):
            if i%31:
                continue
            fields={f.name:f.offset for f in msg.fields}
            if msg.is_bigendian:
                raise ValueError('Unexpected ray endianness')
            def field(name,dtype):
                return np.ndarray((msg.height,msg.width),dtype,buffer=msg.data,
                                  offset=fields[name],strides=(msg.row_step,msg.point_step)).ravel()
            endpoint=np.c_[[field(k,'<f4') for k in ('x','y','z')]].T
            origin=np.c_[[field(k,'<f4') for k in ('origin_x','origin_y','origin_z')]].T
            hit=field('hit','u1')
            ranges=np.linalg.norm(endpoint-origin,axis=1)
            good=(ranges>.15)&np.isfinite(ranges)&(hit==1)
            candidates=np.flatnonzero(good)
            candidates=rng.choice(candidates,min(64,len(candidates)),replace=False)
            frames+=1
            for width,step in modes:
                started=time.perf_counter_ns()
                for row in candidates:
                    start=origin[row].astype(float)
                    ray=endpoint[row].astype(float)-start
                    distance=np.linalg.norm(ray)
                    direction=ray/distance
                    near,far=.15,distance-.025
                    if far<=near:
                        continue
                    expected=traversed(start,direction,near,far,width)
                    sampled=indices(start+np.arange(near,far,step)[:,None]*direction,width)
                    record=values[width,step]
                    record['rays']+=1
                    record['cell_ray_traversals']+=len(expected)
                    record['omissions']+=len(expected-sampled)
                duration[width,step].append((time.perf_counter_ns()-started)*1e-6)
    rows=[]
    for (width,step),count in values.items():
        total=count['cell_ray_traversals']
        rows.append(dict(width_m=width,step_m=step,**count,
             missed_fraction=count['omissions']/total if total else None,
             offline_sample_and_oracle_p50_p99_max_ms=np.percentile(duration[width,step],[50,99,100]).tolist()))
    save(OUT/'MR/ray_sampling.json',dict(source_tag=SOURCE_TAG,source_sha256=sha(bag),frames=frames,rows=rows,
         scope='Subsampled pre-arm native finite rays, before map-dependent near-field eligibility. No-return, held-map conditioning, temporal updates or full trajectory are not reconstructed. Accounting denominator is ray–cell intersections, not unique cells. Guard=.025 m and near=.15 m fixed across modes.'))
    print('RAY_RESOLUTION',frames,[(r['rays'],r['missed_fraction']) for r in rows],flush=True)


def lattice_coverage():
    with np.load(TRAINING,allow_pickle=False) as data:
        x=data['x']
        supervision=data['valid_fov'].any(axis=1)
    axes=[np.unique(x[:,i].astype(float)) for i in range(3)]
    fine_ids=np.indices(tuple(SHAPE*2)).reshape(3,-1).T
    fine=LOW+.0125+fine_ids*.025
    inside=np.all((fine>=[a[0]-1e-7 for a in axes])&(fine<=[a[-1]+1e-7 for a in axes]),axis=1)
    p=fine[inside]
    coords=np.array([np.searchsorted(a,x[:,i]) for i,a in enumerate(axes)])
    lattice=np.zeros(tuple(map(len,axes))+(supervision.shape[-1],),bool)
    lattice[tuple(coords)]=supervision
    lo=[np.clip(np.searchsorted(a,p[:,i],side='right')-1,0,len(a)-1) for i,a in enumerate(axes)]
    hi=[np.clip(np.searchsorted(a,p[:,i]),0,len(a)-1) for i,a in enumerate(axes)]
    import itertools
    count=sum(lattice[tuple((hi[d] if bit[d] else lo[d]) for d in range(3))].astype(int)
              for bit in itertools.product((0,1),repeat=3))
    coarse=np.array(read(PRIOR)['cells'],int)
    if len(set(coarse))!=1227:
        raise ValueError('Bootstrap count differs')
    parent=np.ravel_multi_index(tuple((fine_ids//2).T),tuple(SHAPE))
    fine_priors=fine[np.isin(parent,coarse)]
    mask=load_mask22(MASK)
    fine_mask=fine[np.isin(parent,[np.ravel_multi_index(k,tuple(SHAPE)) for k in mask])]
    overlap=[]
    # MR-5 is the only read of test geometry, so inspect development worlds only.
    for row in read(STUDY/'viscdf_round29/GEN/final_manifest.json')['scenes']:
        if row['split']!='development':
            continue
        pri=np.zeros(len(fine_priors),bool)
        m=np.zeros(len(fine_mask),bool)
        for b in row['obstacles']:
            center=np.asarray(b['center_m'])
            width=np.asarray(b['size_m'])/2 + .0125
            pri |= (abs(fine_priors-center)<=width+1e-12).all(axis=1)
            m |= (abs(fine_mask-center)<=width+1e-12).all(axis=1)
        overlap.append(dict(scene=row['index'],prior_intersections=int(pri.sum()),mask_intersections=int(m.sum())))
    save(OUT/'MR/lattice_coverage.json',dict(workspace_coarse=int(np.prod(SHAPE)),workspace_fine=len(fine),
         fine_points_in_training_bounds=int(inside.sum()),coverage_percent=100*inside.mean(),
         training_ranges=[[float(a[0]),float(a[-1])] for a in axes],
         training_step_m=[float(np.median(np.diff(a))) for a in axes],
         per_head_inside_range_any_corner=(count>0).sum(axis=0).tolist(),
         per_head_inside_range_all_corners=(count==8).sum(axis=0).tolist(),
         coarse_prior=len(coarse),fine_prior=len(fine_priors),coarse_mask=len(mask),fine_mask=len(fine_mask),
         development_overlaps=overlap,training_sha256=sha(TRAINING),
         note='Spatial range and the archived finite q0 supervision mask are separate. No V25 or online tests.'))
    print('LATTICE_COVERAGE',len(fine),int(inside.sum()),flush=True)


if __name__=='__main__':
    import sys
    compare_rays() if sys.argv[1]=='rays' else lattice_coverage()

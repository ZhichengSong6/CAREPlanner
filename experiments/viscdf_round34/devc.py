"""Design development-only channel ladders using the registered Round33 PRM."""
import collections
import hashlib
import json
import math
import re
import time
import sys
from pathlib import Path

import numpy as np

from common34 import OUT, R32, STUDY, read, save, sha
from map_resolution import FrozenGeometry, Roadmap, SEEDS, scenario_paths
from gen_prior_check import overlap
from cube_inputs32 import load_mask22

BASE = STUDY/'viscdf_round25/GEN_versions/v1_native50/accepted/GEN'
CHECKS = STUDY/'viscdf_round29/GEN/final_checks.json'
FAMILIES = (6,19,26,39)
BANDS = ((.020,.030),(.030,.045),(.045,.060),(.060,.080))
BUDGET_SECONDS = 1800.
BOTTLE_BOXES = {6:(0,1),19:(0,1),26:(0,),39:(0,1)}
TEMPLATES = {
    6: ((0.,1.),(0.,-1.)),
    19: ((0.,-1.),(0.,1.)),
    26: ((0.,-1.),),
    39: ((0.,-1.),(0.,1.)),
}


def band(clearance):
    if clearance is None:
        return '未定'
    for i,(lo,hi) in enumerate(BANDS,1):
        if lo<=clearance<hi:
            return f'B{i}'
    return '<B1' if clearance<BANDS[0][0] else '>B4'


def published_layout_hashes():
    # This file contains frozen check receipts including hashes. No test world
    # or test layout JSON is loaded; only the published identifiers are returned.
    payload=read(CHECKS)
    hashes={x['scene_sha256'] for x in payload['rows'] if x['split']=='test'}
    if len(hashes)!=29:
        raise RuntimeError('Missing frozen comparison hashes')
    return hashes


def load_scene(index):
    import xml.etree.ElementTree as ET
    folder=BASE/f'{index:02d}'
    path=folder/'scene.world'
    rec=next(r for r in read(CHECKS)['rows'] if r['index']==index and r['split']=='development')
    if sha(path)!=rec['scene_sha256']:
        raise RuntimeError('Development scene differs from frozen receipt')
    boxes=[]
    original=path.read_text()
    for model in ET.fromstring(original).findall('world/model'):
        position=np.fromstring(model.findtext('pose'),sep=' ')
        size=np.fromstring(model.findtext('link/collision/geometry/box/size'),sep=' ')
        assert not position[3:].any()
        boxes.append(dict(center_m=position[:3].tolist(),size_m=size.tolist(),name=model.get('name')))
    return dict(index=index,split='development',case=rec['case'],category=rec['category'],
                obstacles=boxes,world_sha256=rec['scene_sha256']),original


def translated(scene,original,moves):
    boxes=[]
    contents=original
    for i,box in enumerate(scene['obstacles']):
        delta=moves.get(i)
        if delta is None or not np.any(delta):
            boxes.append(box)
            continue
        center=(np.asarray(box['center_m'])+delta).tolist()
        start=contents.index('name="'+box['name']+'"')
        old=re.search(r'<pose>([^<]+)</pose>',contents[start:])
        if old is None:
            raise ValueError('Frozen world has no box pose')
        lo,hi=start+old.start(1),start+old.end(1)
        contents=contents[:lo]+' '.join([*(str(x) for x in center),'0','0','0'])+contents[hi:]
        boxes.append(dict(box,center_m=center))
    return boxes,contents


def valid_layout(boxes):
    xyz_size=[b['center_m']+b['size_m'] for b in boxes]
    size=np.asarray(xyz_size)
    if ((abs(size[:,:2])+size[:,3:5]/2)>.95).any():
        return False
    ids=read(STUDY/'612_round14/matched_prior_1227.json')['cells']
    mask=load_mask22(STUDY/'612_round11/b/phase_e_fixed_mount_voxels.json')
    mask=np.ravel_multi_index(np.array(sorted(mask)).T,(38,38,23))
    return all(overlap(xyz_size,r,.05)['overlap_cells']==0 for r in (ids,mask))


def proposals(index):
    rng=np.random.default_rng(202612113400+index)
    amplitudes=np.arange(0.,.301,.0125)
    for s in amplitudes:
        yield {i:np.array([axis[0]*s,axis[1]*s,0.])
                    for i,axis in zip(BOTTLE_BOXES[index],TEMPLATES[index])}
    for i in range(120):
        moves={}
        for j,axis in zip(BOTTLE_BOXES[index],TEMPLATES[index]):
            scale=rng.choice(amplitudes)
            # Broaden in the outward lateral direction; shift longitudinally within
            # the same corridor family to avoid an arbitrary fixed voxel phase.
            moves[j]=np.array([rng.choice(np.arange(-.10,.101,.025)),
                               float(axis[1])*scale,0.])
        yield moves


def estimate(geom,boxes,witness):
    road=Roadmap(geom,boxes,1)
    indices=np.unique(np.linspace(0,len(witness)-1,25,dtype=int))
    return min(road.metric(witness[j])[0] for j in indices)


def start_unknown(geom, pose):
    ids=read(STUDY/'612_round14/matched_prior_1227.json')['cells']
    mask=load_mask22(STUDY/'612_round11/b/phase_e_fixed_mount_voxels.json')
    index=np.indices((38,38,23)).reshape(3,-1).T
    known=np.zeros(len(index),bool)
    known[ids]=True
    known[np.ravel_multi_index(np.array(sorted(mask)).T,(38,38,23))]=True
    xyz=np.ascontiguousarray(index[~known]*.05+[-.95,-.95,0.])
    out=np.empty(len(xyz),np.float32)
    j=np.empty(len(xyz),np.int32)
    if geom.lib.d1_centers(np.ascontiguousarray(pose),xyz,len(xyz),out,j):
        raise RuntimeError('Bootstrap distance failed')
    return float(out.min())


def frozen_record(trial,lo,hi):
    best=trial['certificate_best_m']
    if best is None:
        return (1,math.inf)
    return (0 if lo<=best<hi else 1,abs(best-(lo+hi)/2))


def generate_family(index,test_hashes):
    geom=FrozenGeometry()
    scene,original=load_scene(index)
    source,old=scenario_paths(scene)
    with np.load(source) as data:
        witness=np.ascontiguousarray(data['q'],float)
    unknown=start_unknown(geom,witness[0])
    alternatives={}
    started=time.monotonic()
    for m in proposals(index):
        boxes,text=translated(scene,original,m)
        identity=hashlib.sha256(text.encode()).hexdigest()
        if identity in test_hashes or identity==scene['world_sha256'] or identity in alternatives:
            continue
        if not valid_layout(boxes):
            continue
        alternatives[identity]=dict(hash=identity,boxes=boxes,xml=text,estimate_m=estimate(geom,boxes,witness),
                                    moves={str(k):v.tolist() for k,v in m.items()})
        if time.monotonic()-started>180:
            break
    if len(alternatives)<4:
        raise RuntimeError('Insufficient distinct eligible layouts')
    used=set()
    results=[]
    for number,(lo,hi) in enumerate(BANDS,1):
        output=OUT/'DEVC'/f'{index:02d}_B{number}.json'
        if output.exists():
            result=read(output)
            used.add(result['world_sha256'])
            results.append(result)
            continue
        t=time.monotonic()
        estimated=sorted((r for r in alternatives.values() if r['hash'] not in used),
                 key=lambda r:(abs(r['estimate_m']-(lo+hi)/2),r['hash']))
        shortlist=estimated[:min(6,len(estimated))]
        evaluated=[]
        for candidate in shortlist:
            if time.monotonic()-t>=BUDGET_SECONDS:
                break
            road=Roadmap(geom,candidate['boxes'],1)
            runs=[road.run(witness,s) for s in SEEDS]
            best=max((r['best_lower_m'] for r in runs if r['best_lower_m'] is not None),default=None)
            result=dict(candidate,runs=runs,certificate_best_m=best)
            evaluated.append(result)
            if best is not None and lo<=best<hi:
                break
        if not evaluated:
            raise RuntimeError('Budget expired before any final certification')
        r=min(evaluated,key=lambda r:frozen_record(r,lo,hi))
        used.add(r['hash'])
        world=output.with_suffix('.world')
        world.parent.mkdir(parents=True, exist_ok=True)
        world.write_text(r.pop('xml'))
        if sha(world)!=r['hash']:
            raise RuntimeError('Recorded world bytes differ')
        summary=dict(source_scene=index,case=scene['case'],source_category=scene['category'],target=f'B{number}',
                     actual_band=band(r['certificate_best_m']),certificate_best_m=r['certificate_best_m'],
                     seed_runs=r['runs'],geometric_proposals_tested=len(evaluated),budget_s=BUDGET_SECONDS,
                     spent_s=time.monotonic()-t,boxes=r['boxes'],translated_box_delta_m=r['moves'],
                     world=str(world),world_sha256=r['hash'],prior_overlap=0,mask_overlap=0,
                     test_hash_collision=False,source_world_sha256=scene['world_sha256'],
                     offline_witness_sha256=sha(source),endpoints_unchanged=True,
                     start_unknown_m=unknown,source_start_unknown_m=unknown,
                     start_distance_scope='Original startup certified FREE/22 mask, before rays; poses and bootstrap mask reused.')
        save(output,summary)
        results.append(summary)
        print('DEVC',index,summary['target'],summary['actual_band'],summary['certificate_best_m'],flush=True)
    return results


def run(index):
    hashes=published_layout_hashes()
    authority=OUT/'DR/devc_generation.json'
    if not authority.exists():
        save(authority,dict(wall_ns=time.time_ns(),seeds=SEEDS,bands_m=BANDS,families=FAMILIES,
            roadmap_script_sha256=sha(Path(sys.modules['map_resolution'].__file__)),
            generation_sha256=sha(__file__),budget_per_variant_s=BUDGET_SECONDS,
            max_certification_attempts_per_variant=6, original_test_layout_hashes_only=True))
    generate_family(index,hashes)


if __name__=='__main__':
    run(int(sys.argv[1]))

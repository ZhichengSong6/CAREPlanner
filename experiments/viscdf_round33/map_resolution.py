"""Offline resolution comparison. Test scenes are consumed only by aggregate search."""
import collections
import ctypes as ct
import heapq
import json
import math
import os
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

from common33 import OUT, R32, ROOT, STUDY, read, save, sha
from cube_inputs32 import load_mask22, source_world
from cube_rejections32 import Poses, batches

R31 = STUDY/'viscdf_round31'
R29 = STUDY/'viscdf_round29'
MASKFILE = STUDY/'612_round11/b/phase_e_fixed_mount_voxels.json'
ORIGIN = np.array([-.95, -.95, 0.])
LATTICE = np.array([38, 38, 23])
CHECKPOINT = ROOT/'.runtime_tmp/c639g06023e1/baseline/fixed/runtime/src/care_collision_cdf/checkpoints/cdf_25mm_v2/model.pt'
CHECKPOINT_SHA = 'd153c5b08af0d2b8ce12da500fe13d5d0b04cfc0d9ce07a2e6ad4d2dfd93a4e6'
SEEDS = tuple(202612113301 + i for i in range(5))
SEED_NODES = 24
EXACT_LIMIT = np.pi/180
DIFFICULT = [6,19,26,39]


def prepare_lattice(factor):
    size = .05/factor
    shape = LATTICE*factor
    ids = np.indices(shape).reshape(3,-1).T
    origin = ORIGIN - .025 + size/2
    xyz = origin + ids*size
    mask = np.zeros(tuple(LATTICE), dtype=bool)
    for i in load_mask22(MASKFILE):
        mask[i] = True
    ignore = mask[tuple((ids//factor).T)]
    return size, ids, xyz, ignore


def occupied_lattice(boxes, factor, floor=True):
    size, ids, xyz, ignore = prepare_lattice(factor)
    radius = size*math.sqrt(3)/2
    occupancy = np.zeros(len(xyz), dtype=bool)
    if floor:
        occupancy |= xyz[:,2] - size/2 <= 1e-12
    for box in boxes:
        center, half = np.array(box['center_m']), np.array(box['size_m'])/2
        occupancy |= (np.abs(xyz-center) <= half+size/2+1e-12).all(axis=1)
    return np.ascontiguousarray(xyz[occupancy & ~ignore]), radius, int(occupancy.sum()), int(ignore.sum())


class FrozenGeometry:
    def __init__(self):
        self.pose = Poses()
        self.lib = self.pose.lib
        arr = np.ctypeslib.ndpointer(np.float64, flags='C_CONTIGUOUS')
        f32 = np.ctypeslib.ndpointer(np.float32, flags='C_CONTIGUOUS')
        i32 = np.ctypeslib.ndpointer(np.int32, flags='C_CONTIGUOUS')
        self.lib.d1_centers.argtypes = [arr, arr, ct.c_int, f32, i32]
        self.lib.d1_displacement.argtypes = [arr]
        self.lib.d1_displacement.restype = ct.c_double
        self.lib.d1_link_name.argtypes = [ct.c_int]
        self.lib.d1_link_name.restype = ct.c_char_p
        sys.path.insert(0,str(ROOT/'.runtime_tmp/viscdf_round25/AVX_final/tree/src/care_collision_cdf/scripts'))
        from collision_cdf_model import CollisionCDF
        import torch
        torch.set_num_threads(1)
        if sha(CHECKPOINT) != CHECKPOINT_SHA:
            raise RuntimeError('Frozen GCDF mismatch')
        self.torch = torch
        self.network = CollisionCDF(str(CHECKPOINT), device='cpu', checkpoint_key='5000', activation='relu')
        self.limits = np.array([[-3.14,3.14],[-2.3,2.3],[-3.14,3.14],[-2.65,2.65],
                                [-3.14,3.14],[-3.14,3.14],[-1.2,1.2]])

    def metric(self, q, xyz, radius):
        q = np.ascontiguousarray(q,float)
        d = np.empty(len(xyz), np.float32)
        owner = np.empty(len(xyz), np.int32)
        if self.lib.d1_centers(q,xyz,len(xyz),d,owner):
            raise RuntimeError(self.lib.d1_error().decode())
        nearest = int(d.argmin())
        clearance = float(d[nearest])-radius
        # Use production near-band and stable capped ranking for the learned check.
        ids = np.flatnonzero(d <= .075)
        ids = ids[np.argsort(d[ids], kind='stable')[:250]]
        learned = None
        if clearance >= 0 and len(ids):
            p = np.column_stack((xyz[ids],np.broadcast_to(q,(len(ids),7)))).astype(np.float32)
            with self.torch.inference_mode():
                learned = float(self.network.model(self.torch.from_numpy(p)).min())
        return clearance, learned, nearest, int(owner[nearest])


def widest(adjacency):
    best = {0: math.inf}
    parent = {}
    heap = [(-math.inf, 0)]
    while heap:
        neg,i = heapq.heappop(heap)
        if i==1:
            route=[1]
            while route[-1]!=0:
                route.append(parent[route[-1]])
            return -neg,route[::-1]
        if -neg != best[i]:
            continue
        for j, margin in adjacency[i].items():
            cap = min(-neg, margin)
            if cap > best.get(j, -math.inf):
                best[j] = cap
                parent[j] = i
                heapq.heappush(heap,(-cap,j))
    return None, []


class Roadmap:
    def __init__(self, geom, boxes, factor):
        self.geom = geom
        self.xyz,self.radius,self.occupied,self.mask = occupied_lattice(boxes,factor)
        self.cache = {}
        self.edges = {}

    def metric(self,q):
        key = q.tobytes()
        if key not in self.cache:
            self.cache[key] = self.geom.metric(q,self.xyz,self.radius)
        return self.cache[key]

    def edge(self, a,b):
        key = tuple(sorted((a.tobytes(),b.tobytes())))
        if key not in self.edges:
            left,right = self.metric(a), self.metric(b)
            if min(left[0],right[0]) < 0 or any(m[1] is not None and m[1]<.01 for m in (left,right)):
                self.edges[key] = None
            else:
                self.edges[key] = self.certify(a,b,left,right,0)
        return self.edges[key]

    def certify(self,a,b,left,right,depth):
        delta = np.ascontiguousarray(b-a)
        bound = self.geom.lib.d1_displacement(delta)/2
        lower = min(left[0],right[0])-bound-1e-7
        if np.sum(abs(delta))<=EXACT_LIMIT and lower>=0:
            return lower
        if depth>=17:
            return lower if np.sum(abs(delta))<=EXACT_LIMIT and lower>=0 else None
        middle = (a+b)/2
        mid = self.metric(middle)
        if mid[0]<0 or (mid[1] is not None and mid[1]<.01):
            return None
        lo = self.certify(a,middle,left,mid,depth+1)
        if lo is None:
            return None
        hi = self.certify(middle,b,mid,right,depth+1)
        return min(lo,hi) if hi is not None else None

    def run(self, witness, seed):
        rng=np.random.default_rng(seed)
        keep=[0]
        for i,q in enumerate(witness[1:-1],1):
            if np.linalg.norm(q-witness[keep[-1]])>=.15:
                keep.append(i)
        keep.append(len(witness)-1)
        hints=witness[keep]
        near=hints[rng.integers(0,len(hints),SEED_NODES)]
        jitter=np.clip(near+rng.normal(0,.06,near.shape),self.geom.limits[:,0],self.geom.limits[:,1])
        nodes=np.vstack((hints[0],hints[-1],hints[1:-1],jitter))
        adj=[{} for _ in nodes]
        sequence=[0,*range(2,len(hints)),1]
        proposals={tuple(sorted(x)) for x in zip(sequence[:-1],sequence[1:])}
        # Alternative edges use seeded neighbors, identical at both resolutions.
        for i,q in enumerate(nodes):
            d = np.linalg.norm(nodes-q,axis=1)
            candidates = np.argsort(d,kind='stable')[1:5]
            proposals.update(tuple(sorted((i,int(j)))) for j in candidates if d[j]<=.45)
        metrics=[self.metric(q) for q in nodes]
        visited=set()
        possible=[]
        for i,j in sorted(proposals):
            left,right=metrics[i],metrics[j]
            cap=min(left[0],right[0])
            if cap>=0 and all(row[1] is None or row[1]>=.01 for row in (left,right)):
                adj[i][j]=adj[j][i]=cap
                possible.append((i,j))
        certified=0
        best,route=widest(adj)
        while route:
            unsettled=[tuple(sorted(pair)) for pair in zip(route[:-1],route[1:])
                       if tuple(sorted(pair)) not in visited]
            if not unsettled:
                break
            # No unknown edge can certify more than its endpoint minimum.
            # Visit only edges on the optimistic best route and tighten them.
            i,j=min(unsettled,key=lambda pair:adj[pair[0]][pair[1]])
            cap=self.edge(nodes[i],nodes[j])
            visited.add((i,j))
            if cap is None:
                del adj[i][j]
                del adj[j][i]
            else:
                certified+=1
                adj[i][j]=adj[j][i]=cap
            best,route=widest(adj)
        return dict(seed=seed,best_lower_m=best,nodes=len(nodes),possible_edges=len(possible),
                    attempted_edges=len(visited),certified_edges=certified,route_nodes=len(route))


def scenario_paths(scene):
    if 'slot' in scene:
        cert = scene['certification']
        file = cert.get('path_file', scene['native50_path_file'])
        return Path(file), cert.get('minimum_primitive_continuous_lower_bound_m')
    box = R31/'P1/search'/('actual_guard_development.json' if scene['split']=='development' else 'actual_guard_test_sealed.zip')
    if scene['split']=='development':
        row = next(r for r in read(box)['rows'] if r['index']==scene['index'])
    else:
        with zipfile.ZipFile(box) as archive:
            row=json.loads(archive.read('%02d.json'%scene['index']))
    record = next(r for r in row['records'] if r['qualified'])
    data=record['result']
    path=Path(data.get('path_file',Path(record['file']).with_suffix('.npz')))
    expected=data.get('path_sha256',data.get('witness_sha256'))
    if sha(path)!=expected:
        raise RuntimeError('Archived geometry path SHA changed')
    minimum=data.get('minimum_primitive_continuous_lower_bound_m',data.get('metric_continuous_lower_m'))
    return path,minimum


def preregister():
    path=OUT/'MR/protocol.json'
    value=dict(seed_list=SEEDS,random_local_proposals_per_seed=SEED_NODES,
       edge_k=4,edge_radius_rad=.45,jitter_rad=.06,hint_spacing_rad=.15,
       widths_m=[.05,.025],grid_alignment='2.5 cm splits each existing 5 cm voxel into 8',
       mask='Retain physical volume: 22 original cells and their 176 subcells',
       floor='Cells intersecting physical z=0 plane, including boundary',
       learned_threshold=.01,geometry_certificate_roundoff_m=1e-7,
       method='Lazy max-min PRM. Verify an edge only as needed, refining until positive geometry lower bound and no more than one degree joint L1 between learned checks.',
       erratum_scope='Previous exhaustive edge evaluation was stopped for computation time. Its partial development and sealed test records were isolated without reading test details. All scenes use one version of this certificate procedure.',
       details_test_sealed=True,bounds='Best certified roadmap bottleneck, not a global optimum',
       source_sha256=sha(__file__))
    if path.exists():
        if read(path)['source_sha256']!=value['source_sha256']:
            raise RuntimeError('Registered resolution script changed')
    else:
        save(path,dict(value,wall_ns=time.time_ns()))


def evidence(geom,scene):
    if 'q_start' in scene:
        path = Path(scene['task_source'])
        previous = None
        witness = np.linspace(scene['q_start'],scene['q_goal'],32)
    else:
        path,previous=scenario_paths(scene)
        with np.load(path) as source:
            witness=np.ascontiguousarray(source['q'],float)
    versions=[]
    for factor in (1,2):
        roadmap=Roadmap(geom,scene['obstacles'],factor)
        runs=[roadmap.run(witness,s) for s in SEEDS]
        available=[r['best_lower_m'] for r in runs if r['best_lower_m'] is not None]
        versions.append(dict(width_m=.05/factor,best_lower_m=max(available,default=None),
                     runs=runs,occupied=roadmap.occupied,masked=roadmap.mask,
                     endpoint_upper_m=min(roadmap.metric(witness[0])[0],roadmap.metric(witness[-1])[0])))
    return dict(scene=scene.get('name',scene.get('index',scene.get('slot'))),category=scene['category'],
                previous_certificate_m=previous, rounds=versions,input_sha256=sha(path))


def bin_margin(x):
    if x is None:
        return '未定'
    return '<2' if x<.002 else '2–10' if x<.010 else '10–20' if x<.020 else '≥20'


def search(test=False):
    preregister()
    geom=FrozenGeometry()
    scenes=[s for s in read(R29/'GEN/final_manifest.json')['scenes']
            if (s['split']=='test')==test]
    if not test:
        for s in read(R31/'DEVB/evaluation_manifest.json')['scenes']:
            scenes.append(dict(s,name='devB-%02d'%s['slot']))
        from devb31 import TASKS
        tasks=read(TASKS)['cases']
        for item in read(R32/'P1/reference_facts.json')['rows']:
            if item.get('scene') is not None:
                continue
            case=int(item['case'])
            world=source_world(R32,item['tag'])
            task=tasks[case]
            scenes.append(dict(name='old-'+item['layout']+'-'+str(item['case']),category='old9',
                q_start=task['initial_q'],q_goal=task['terminal_best_q'],task_source=str(TASKS),
                obstacles=[dict(center_m=b['center'],size_m=b['size']) for b in world['boxes']]))
    folder=OUT/'MR'/('sealed_details' if test else 'development')
    folder.mkdir(parents=True,exist_ok=True)
    if test:
        os.chmod(folder,0o700)
    records=[]
    for i,scene in enumerate(scenes):
        file=folder/('%02d.json'%i)
        if file.exists():
            row=read(file)
        else:
            row=evidence(geom,scene)
            save(file,row)
        records.append(row)
        print('MR5_AGGREGATE_PROGRESS' if test else 'MR1_PROGRESS',i+1,len(scenes),flush=True)
    if test:
        counts=collections.defaultdict(collections.Counter)
        for row in records:
            for level in row['rounds']:
                counts[(row['category'],str(level['width_m']))][bin_margin(level['best_lower_m'])]+=1
        seal=OUT/'MR/test_details_sealed.zip'
        with zipfile.ZipFile(seal,'w',zipfile.ZIP_DEFLATED) as archive:
            for i in range(len(scenes)):
                file=folder/('%02d.json'%i)
                target=zipfile.ZipInfo(file.name,(1980,1,1,0,0,0))
                target.compress_type=zipfile.ZIP_DEFLATED
                archive.writestr(target,file.read_bytes())
        os.chmod(seal,0o600)
        save(OUT/'MR/test_aggregate.json',dict(counts=[dict(category=k[0],width_m=float(k[1]),
             bins=v) for k,v in sorted(counts.items())],sealed_sha256=sha(seal),scenes=len(scenes)))
    else:
        save(OUT/'MR/development_widest.json',dict(rows=records,scene_count=len(scenes),
             old_tasks_included=sum(r['category']=='old9' for r in records)))


def replay_rejections():
    preregister()
    geom=FrozenGeometry()
    totals=collections.defaultdict(collections.Counter)
    field=R31/'P3/rejection_truth'
    snapshots=[]
    for record in sorted(field.glob('c*.json')):
        truth=read(record)
        if 'summary' not in truth:
            continue
        tag=truth['summary']['tag']
        result_file=OUT/'MR/rejection_replay'/(tag+'.json')
        if result_file.exists():
            result=read(result_file)
        else:
            root = R31 if (R31/'windows'/tag/'world_observer.json').exists() else R29
            world=source_world(root,tag)
            boxes=[dict(center_m=b['center'],size_m=b['size']) for b in world['boxes']]
            grid=Roadmap(geom,boxes,2)
            data, source=batches(tag,truth['summary']['capture_sha256'])
            rows=[]
            for original in truth['rows']:
                identity=tuple(map(str,original['identity']))
                batch=data.get(identity)
                status='unbound'
                if batch is not None and not batch['malformed']:
                    curve=np.asarray(batch['curve']['q'],float).reshape(-1,7)
                    tail=np.asarray(batch['q_linearization_flat'],float).reshape(-1,7)
                    status='geometry_and_learned_sampled_pass'
                    for q in np.unique(np.vstack((curve,tail)),axis=0):
                        metric=grid.metric(q)
                        if metric[0]<0 or (metric[1] is not None and metric[1]<.01):
                            status='still_rejected'
                            break
                rows.append(dict(id=original['evidence_id'],category=original['classification'],status=status))
            result=dict(rows=rows,world_sha256=world['sha256'],candidate_sha256=sha(source))
            save(result_file,result)
        for row in result['rows']:
            totals[row['category']][row['status']]+=1
        snapshots.append(dict(tag=tag,table_sha256=sha(result_file)))
        print('MR2_REPLAY_PROGRESS',len(snapshots),flush=True)
    if sum(sum(v.values()) for v in totals.values())!=2289:
        raise RuntimeError('MR2 did not cover the registered denominator')
    save(OUT/'MR/rejection_replay.json',dict(counts=totals,windows=snapshots,
       scope='Perfect 25 mm map. Exact originally logged candidate and final request linearization knots. Sampled full-map primitive and GCDF checks only, not a rerun of the online gate; unbound remains unbound.'))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['development','test','rejections'])
    action=parser.parse_args().action
    replay_rejections() if action=='rejections' else search(action=='test')

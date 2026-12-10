"""Replay exact historical final batches; no scene truth or new online input."""
import collections
import ctypes as ct
import hashlib
import json
from pathlib import Path
import numpy as np
from common32 import ROOT,R31,OUT,sha,save,time
from cube_geometry32 import NativeCubes


class Poses:
    def __init__(self):
        self.library=ROOT/'.runtime_tmp/viscdf_round31/D1/d1_geometry.so'
        self.lib=ct.CDLL(str(self.library));array=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')
        self.lib.d1_init.argtypes=[ct.c_char_p,ct.c_char_p]
        self.lib.d1_shapes.argtypes=[array,array]
        self.lib.d1_error.restype=ct.c_char_p
        urdf=ROOT/'.runtime_tmp/viscdf_round25/AVX_final/tree/src/arm_description/urdf/Arm_with_self_filter_collision.urdf'
        self.count=self.lib.d1_init(str(urdf).encode(),str(urdf).encode())
        if self.count!=21:raise RuntimeError(self.lib.d1_error().decode())
        self.cache=collections.OrderedDict()

    def shapes(self,q):
        q=np.ascontiguousarray(q,float).reshape(7);key=q.tobytes()
        if key not in self.cache:
            output=np.empty((self.count,18))
            if self.lib.d1_shapes(q,output)!=self.count:raise RuntimeError(self.lib.d1_error().decode())
            self.cache[key]=output
            if len(self.cache)>4096:self.cache.popitem(last=False)
        return self.cache[key]


def batches(tag,expected):
    direct=ROOT/'.runtime_tmp'/tag/'baseline/fixed/runtime/outputs/cdf_model_ab'/(tag+'_rejections.jsonl')
    bound=R31/'decision_audit'/tag/'final_gcdf_evidence.jsonl'
    path=direct if direct.exists() else bound
    if not path.exists() or sha(path)!=expected:raise RuntimeError('Exact historical final batch unavailable '+tag)
    output={}
    for line in path.open():
        batch=json.loads(line);diag=batch['diagnostic']
        if hashlib.sha256(json.dumps(batch['curve'],sort_keys=True,separators=(',',':')).encode()).hexdigest()!=batch['curve_sha256']:
            raise RuntimeError('Historical audited curve content SHA mismatch')
        key=tuple(str(x) for x in [*diag['transfer_key'],diag['raw_candidate_stamp_ns'],batch['batch_stamp_ns']])
        if key in output:raise RuntimeError('Duplicate native final identity')
        output[key]=batch
    return output,path


def replay(batch,poses,kernel):
    if batch['malformed']:return dict(unchanged_blocker='native malformed final batch',minimum_cube_m=None)
    n=batch['num_pairs'];sources=np.asarray(batch['source_type']);distance=np.asarray(batch['distance'],float)
    q=np.asarray(batch['q_linearization_flat'],float).reshape(n,7)
    xyz=np.asarray(batch['point_flat'],float).reshape(n,3)
    soft=batch['diagnostic']['research_soft_unknown']
    hard=distance[sources==1] if soft else distance
    learned_bad=bool(np.any(hard<float(batch['learned_threshold'])))
    groups={}
    for i in np.flatnonzero(sources==1):groups.setdefault(q[i].tobytes(),[]).append(int(i))
    minimum=float('inf');witness=None
    for indices in groups.values():
        i=indices[0];shapes=poses.shapes(q[i]);values=kernel.distances(shapes,xyz[indices])
        j,k=np.unravel_index(values.argmin(),values.shape)
        if values[j,k]<minimum:
            minimum=float(values[j,k]);witness=dict(pair_index=indices[k],primitive_index=int(j),q=q[i].tolist(),point=xyz[indices[k]].tolist())
        # Every negative is already a conclusive cube rejection for every
        # nonnegative delta. Do not pretend its early minimum is global.
        if minimum<0:return dict(unchanged_blocker='learned threshold' if learned_bad else None,
            minimum_cube_m=minimum,minimum_scope='negative witness; remaining pairs not needed for reject',witness=witness,
            occupied_pairs=int(np.count_nonzero(sources==1)))
    return dict(unchanged_blocker='learned threshold' if learned_bad else None,
        minimum_cube_m=minimum if groups else None,
        minimum_scope='all recorded occupied pairs' if groups else 'empty occupied pair set',
        witness=witness,occupied_pairs=int(np.count_nonzero(sources==1)))


def run(production_flags=False,libfcl_candidate=False):
    from common32 import TMP
    library=TMP/'CUBE/cube_kernel32_libfcl.so' if libfcl_candidate else TMP/'CUBE/cube_kernel32_production_flags.so' if production_flags else None
    suffix='_libfcl' if libfcl_candidate else '_production_flags' if production_flags else ''
    poses=Poses();kernel=NativeCubes(library);windows=[]
    for path in sorted((R31/'P3/rejection_truth').glob('c*.json')):
        truth=json.loads(path.read_text())
        if 'summary' not in truth:continue
        tag=truth['summary']['tag'];target=OUT/'CUBE'/('rejection_windows'+suffix)/(tag+'.json')
        if target.exists():windows.append(json.loads(target.read_text()));continue
        data,source=batches(tag,truth['summary']['capture_sha256']);rows=[]
        for original in truth['rows']:
            identity=tuple(str(v) for v in original['identity']);batch=data.get(identity)
            if batch is None:
                # Existing UNKNOWN/protocol failures are unchanged by an
                # occupied geometry replacement, not silently called passes.
                metrics=dict(unchanged_blocker=original['evidence'].get('reason','unbound original terminal rejection'),
                    minimum_cube_m=None,minimum_scope='not a bound occupied batch')
            else:metrics=replay(batch,poses,kernel)
            zero_pass=not metrics['unchanged_blocker'] and (metrics['minimum_cube_m'] is None or metrics['minimum_cube_m']>=0.)
            rows.append(dict(evidence_id=original['evidence_id'],classification=original['classification'],
                identity=list(identity),batch_curve_sha256=original.get('batch_curve_sha256'),
                **metrics,delta0_retained_final_predicate_pass=zero_pass))
        result=dict(tag=tag,rejections=len(rows),rows=rows,source=str(source),source_sha256=sha(source),
            original_classification_sha256=sha(path),original_learned_threshold_unchanged=True,
            real_scene_geometry_not_read=True,wall_ns=time.time_ns())
        save(target,result);windows.append(result)
        print('CUBE2_WINDOW',tag,len(rows),'delta0_pass',sum(r['delta0_retained_final_predicate_pass'] for r in rows),flush=True)
    rows=[r for w in windows for r in w['rows']]
    if len(rows)!=2289:raise RuntimeError('Historical denominator differs')
    classes=collections.Counter(r['classification'] for r in rows)
    if classes['voxel_inflation']!=1547:raise RuntimeError('Registered voxel denominator differs')
    save(OUT/'CUBE'/('CUBE2_delta0'+suffix+'.json'),dict(rejections=len(rows),classes=dict(classes),
        delta_m=0.,diagnostic_upper_limit_on_possible_accepts_for_any_nonnegative_delta=True,
        counts={name:dict(total=count,reversed=sum(r['delta0_retained_final_predicate_pass'] for r in rows if r['classification']==name)) for name,count in classes.items()},
        pose_library=str(poses.library),pose_library_sha256=sha(poses.library),
        candidate_library=str(kernel.library),candidate_library_sha256=sha(kernel.library),
        not_online_qualification=True,no_new_scene_or_saved_path_used_by_planner=True))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--production-flags',action='store_true');parser.add_argument('--libfcl-candidate',action='store_true')
    args=parser.parse_args();run(production_flags=args.production_flags,libfcl_candidate=args.libfcl_candidate)

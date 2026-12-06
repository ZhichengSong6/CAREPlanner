"""Exact BVH queries initialized by distances to a subset of the same union.

Eight existing nearest joint poses supply an initial upper bound. They never
replace the full filled union: the unchanged BVH still searches every region
whose lower bound can improve it. Zero subset distance already proves zero
full-union distance. No pose, point, state age, error rule or statistic changes.
"""
import ctypes as ct,math,subprocess,sys
import numpy as np
from scipy.spatial import cKDTree
from round25_common import *
import filled_swept_frame as frame
import filled_swept_pruned as pruned
f=frame.f
BASE=f.PrimitiveUnion

def build():
    original=Path(__file__).with_name('swept_primitive_union.cpp')
    old=json.loads((f.FILLED/'native_build.json').read_text())
    if sha(original)!=old['source_sha256']:raise RuntimeError('Canonical primitive engine changed')
    text=original.read_text()
    changes=[('double* result){','double* result,const int* hints,int hint_count,int points_per_pose){'),
      ('  Union u;u.bodies.reserve',
       '  if(hint_count<1||points_per_pose<1||count%points_per_pose)throw std::runtime_error("Invalid query hint dimensions");\n'
       '  for(std::size_t i=0;i<std::size_t(count/points_per_pose)*hint_count;++i)if(hints[i]<0||hints[i]>=poses)throw std::runtime_error("Hint is not a member of the predicted union");\n'
       '  Union u;u.bodies.reserve'),
      ('  // Remove only exactly identical filled sets.',
       '  const std::vector<Body> hint_bodies=u.bodies;\n  // Remove only exactly identical filled sets.'),
      ('result[i]=std::sqrt(u.search(0,p,std::numeric_limits<double>::infinity()));',
       'double upper=std::numeric_limits<double>::infinity();\n'
       '   for(int k=0;k<hint_count;++k)for(int part=0;part<parts;++part)upper=std::min(upper,Union::distance2(hint_bodies[std::size_t(hints[(i/points_per_pose)*hint_count+k])*parts+part],p));\n'
       '   result[i]=upper==0.?0.:std::sqrt(u.search(0,p,upper));')]
    for a,b in changes:
        if text.count(a)!=1:raise RuntimeError('Canonical engine structure differs')
        text=text.replace(a,b,1)
    folder=TMP/'filled_seeded'/hashlib.sha256(text.encode()).hexdigest()[:20];folder.mkdir(parents=True,exist_ok=True)
    source=folder/'seeded.cpp';binary=folder/'seeded.so'
    if source.exists()and source.read_text()!=text:raise RuntimeError('Generated source changed')
    if not source.exists():source.write_text(text)
    if not binary.exists():subprocess.run(['c++','-std=c++14','-O3','-ffp-contract=off','-fopenmp','-shared','-fPIC',str(source),'-o',str(binary)],check=True)
    result=dict(source=str(source),source_sha256=sha(source),binary=str(binary),sha256=sha(binary),
        canonical_source_sha256=sha(original),execution_source_sha256=sha(__file__),offline_only=True)
    receipt=f.FILLED/'seeded_build.json'
    if receipt.exists()and json.loads(receipt.read_text())!=result:raise RuntimeError('Seeded build registration changed')
    save(receipt,result);return result

class SeededPrimitive(BASE):
    def __init__(self):
        row=json.loads((f.FILLED/'seeded_build.json').read_text())
        if sha(row['binary'])!=row['sha256']or sha(__file__)!=row['execution_source_sha256']:raise RuntimeError('Seeded build changed')
        self.lib=ct.CDLL(row['binary']);self.lib.spu_error.restype=ct.c_char_p
        d=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS');i=np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS')
        self.lib.spu_distances.argtypes=[d,ct.c_int,i,d,d,ct.c_int,d,ct.c_int,d,i,ct.c_int,ct.c_int]
        self.hints=None
    def distance(self,frames,kinds,dims,offsets,points):
        frames=np.ascontiguousarray(frames,float);points=np.ascontiguousarray(points,float).reshape(-1,3)
        kinds=np.ascontiguousarray(kinds,np.int32);dims=np.ascontiguousarray(dims,float);offsets=np.ascontiguousarray(offsets,float)
        hints,points_per_pose=self.hints;hints=np.ascontiguousarray(hints,np.int32)
        if hints.ndim!=2 or hints.shape[0]*points_per_pose!=len(points):raise RuntimeError('Actual pose/query hint binding differs')
        out=np.empty(len(points))
        if self.lib.spu_distances(frames,len(frames),kinds,dims,offsets,len(kinds),points,len(points),out,hints,hints.shape[1],points_per_pose):raise RuntimeError(self.lib.spu_error().decode())
        return out

class SeededFrame(frame.FrameUnion,SeededPrimitive):
    def distance_with_hints(self,frames,kinds,dims,offsets,points,hints,points_per_pose):
        self.hints=(hints,points_per_pose)
        return self.distance(frames,kinds,dims,offsets,points)

def seeded_swept(actual,frames,q21,aligned,qfamily):
    if f.SHAPES is None:f.SHAPES=f.shapes();f.ENGINE=SeededFrame()
    p21=f.original.ORACLE.transforms(q21);pfamily=f.original.ORACLE.transforms(qfamily)
    sampled=np.zeros((len(actual),7,2));solid=np.zeros_like(sampled);joint=np.zeros(7)
    for j,link in enumerate(LINKS):
        scale=f.original.LEVER[j];k21=min(8,len(q21));kf=min(8,len(qfamily))
        _,i=cKDTree(q21*scale).query(actual*scale,k=k21,eps=0.);i=np.asarray(i).reshape(len(actual),k21);h21=i.copy()
        poses=np.concatenate((q21[i],aligned[:,None,:]),axis=1)
        solid[:,j,0],_=f.original.link_witness_error(link,actual,frames,poses)
        _,i=cKDTree(qfamily*scale).query(actual*scale,k=kf,eps=0.);i=np.asarray(i).reshape(len(actual),kf);hfamily=i.copy()
        poses=np.concatenate((qfamily[i],poses),axis=1)
        solid[:,j,1],selected=f.original.link_witness_error(link,actual,frames,poses)
        joint=np.maximum(joint,abs(actual-selected).max(axis=0))
        points=np.vstack([p['points']for p in f.original.PARTS if p['link']==link])
        for family,pred,hints in((0,p21,h21),(1,pfamily,hfamily)):
            upper=solid[:,j,family];order=np.argsort(-upper,kind='stable');cursor=0;maximum=0.
            while cursor<len(order):
                remaining=order[cursor:];eligible=remaining[upper[remaining]+1e-9>=maximum]
                if not len(eligible):break
                chosen=eligible[:64]if cursor==0 else eligible
                cursor=int(np.flatnonzero(order==chosen[-1])[0])+1
                truth=f.original.world(frames[link][chosen],points)
                distance=f.ENGINE.distance_with_hints(pred[link],*f.SHAPES[link],truth.reshape(-1,3),hints[chosen],len(points))
                value=distance.reshape(len(chosen),len(points)).max(axis=1)
                if np.any(value>upper[chosen]+1e-9):raise RuntimeError('Material distance exceeds whole-body witness')
                sampled[chosen,j,family]=value;maximum=max(maximum,float(value.max()))
    if np.any(sampled[:,:,1].max(axis=0)>sampled[:,:,0].max(axis=0)+2e-12)or np.any(solid[:,:,1]>solid[:,:,0]+1e-12):raise RuntimeError('Delay-family maximum increased')
    return sampled,solid,joint

def check():
    build();plain=frame.FrameUnion();seeded=SeededFrame();rng=np.random.RandomState(2026120761);synthetic=[]
    for kind,dims in((0,[.3,.2,.5]),(1,[.12,.4,0]),(2,[.15,0,0])):
        frames=np.repeat(np.eye(4)[None],13,axis=0)
        for matrix in frames:
            rotation,_=np.linalg.qr(rng.normal(size=(3,3)))
            if np.linalg.det(rotation)<0:rotation[:,0]*=-1
            matrix[:3,:3]=rotation;matrix[:3,3]=rng.uniform(-.5,.5,3)
        points=rng.uniform(-.8,.8,(600,3));offset=np.eye(4);offset[:3,3]=[.07,-.04,.03]
        hints=rng.randint(0,len(frames),(600,3)).astype(np.int32)
        a=plain.distance(frames,[kind],[dims],[offset],points)
        b=seeded.distance_with_hints(frames,[kind],[dims],[offset],points,hints,1)
        delta=float(abs(a-b).max())
        if delta>2e-12:raise RuntimeError('Seeded full-union query changed geometry')
        synthetic.append(dict(kind=kind,poses=13,queries=600,maximum_difference_m=delta))
    root=TMP/'filled_seeded_check'/sha(__file__)[:16];root.mkdir(parents=True,exist_ok=True)
    namespace=root/'namespace';namespace.mkdir(exist_ok=True)
    for name,target in(('TB3',OUT/'TB3'),('TB_D2',root)):
        p=namespace/name
        if not p.exists():p.symlink_to(target,target_is_directory=True)
    f.original.OUT=namespace;f.original.swept=seeded_swept;f.original.DELAYS=json.loads((f.FILLED/'registration.json').read_text())['latencies_ns']
    names=('V4_0452','boundary_0197','TB1_fit_0000','TB1_fit_0060','TB1_fit_0120')
    rows=f.original.group([r for r in f.original.dd.entries()if r['id']in names]);tests=[]
    if len(rows)!=len(names):raise RuntimeError('Missing seeded equivalence cases')
    for row in rows:
        old=json.loads((f.FILLED/'trials'/(row['id']+'.json')).read_text());a=np.asarray(row['trial_max_error_m']);b=np.asarray(old['trial_max_error_m'])
        if not np.array_equal(a[:,[0,2,4]],b[:,[0,2,4]])or not np.array_equal(row['joint_common_sweep_witness_error_rad'],old['joint_common_sweep_witness_error_rad']):raise RuntimeError('Seeded query changed body/joint witnesses')
        delta=float(abs(a[:,[1,3]]-b[:,[1,3]]).max())
        if delta>2e-12:raise RuntimeError('Seeded trial maximum changed')
        tests.append(dict(id=row['id'],maximum_filled_distance_difference_m=delta,body_joint_witnesses_bitwise_identical=True,old_wall_s=old['wall_s'],seeded_wall_s=row['wall_s']))
    save(f.FILLED/'seeded_equivalence.json',dict(passed=True,source_sha256=sha(__file__),build_sha256=sha(f.FILLED/'seeded_build.json'),
        canonical_source_sha256=sha(f.__file__),maximum_pruning_proof_sha256=sha(f.FILLED/'maximum_pruning_checks.json'),
        synthetic=synthetic,counterexamples=tests,tolerance_m=2e-12,new_physical_trials=0,
        proof='Every hint is an actual pose index in the unchanged full predicted union. Its filled-subset distance is an upper bound on full-union distance; initialize the unchanged outward-bounded BVH search with it. Full union, all query points and canonical maxima are unchanged.'))
    print('Seeded exact filled-union equivalence PASS',tests,flush=True)

def run():
    proof=json.loads((f.FILLED/'seeded_equivalence.json').read_text())
    if not proof['passed']or proof['source_sha256']!=sha(__file__)or proof['build_sha256']!=sha(f.FILLED/'seeded_build.json')or proof['canonical_source_sha256']!=sha(f.__file__):raise RuntimeError('Current seeded equivalence proof required')
    f.swept=seeded_swept;original_save=f.original.save
    def marked(path,value):
        if isinstance(value,dict)and'trial_max_error_m'in value:value=dict(value,seeded_execution_sha256=sha(__file__),seeded_equivalence_sha256=sha(f.FILLED/'seeded_equivalence.json'))
        return original_save(path,value)
    f.original.save=marked
    import filled_swept_parallel as scheduler
    scheduler.run()

if __name__=='__main__':
    with allocation('Exact seeded BVH filled-sweep diagnostic'):
        check()if '--check'in sys.argv else run()

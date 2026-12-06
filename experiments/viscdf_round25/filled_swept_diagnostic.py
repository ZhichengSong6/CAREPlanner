"""TB-D2: filled primitive unions, not distances to sparse predicted vertices.

Finite1ms predicted-pose unions give an upper bound on the continuous sweep
distance. A separate original common-pose material bound covers each entire
actual primitive and is the conservative statistic used for diagnostic fits.
All existing TB3 tables, predictor and physical datasets remain immutable.
"""
import ctypes as ct,multiprocessing,subprocess,sys
from xml.etree import ElementTree as ET
import numpy as np
from scipy.spatial import cKDTree
from round25_common import *
import brake_swept_diagnostic as original
from fit_methods import fit,indices

FILLED=OUT/'TB_D2/filled';SHAPES=None;ENGINE=None
METRICS=['same_time_whole_primitive_upper','L21_actual_support_to_filled_pose_union',
    'L21_whole_primitive_witness_upper','delay_union_actual_support_to_filled_pose_union','delay_union_whole_primitive_witness_upper']

def build():
    source=Path(__file__).with_name('swept_primitive_union.cpp');folder=TMP/'filled_union';folder.mkdir(exist_ok=True)
    binary=folder/(sha(source)[:20]+'.so');command=['c++','-std=c++14','-O3','-ffp-contract=off','-fopenmp','-shared','-fPIC',str(source),'-o',str(binary)]
    receipt=FILLED/'native_build.json'
    if receipt.exists():
        previous=json.loads(receipt.read_text())
        if previous['source_sha256']!=sha(source)or previous['sha256']!=sha(binary):raise RuntimeError('Previously checked filled geometry build changed')
        return previous
    if not binary.exists():subprocess.run(command,check=True)
    row=dict(binary=str(binary),sha256=sha(binary),source=str(source),source_sha256=sha(source),compile_command=command,offline_only=True,ROS_dependency=False)
    save(FILLED/'native_build.json',row);return row

class PrimitiveUnion:
    def __init__(self):
        row=json.loads((FILLED/'native_build.json').read_text())
        if sha(row['binary'])!=row['sha256']or sha(row['source'])!=row['source_sha256']:raise RuntimeError('Filled geometry engine changed')
        self.lib=ct.CDLL(row['binary']);self.lib.spu_error.restype=ct.c_char_p
        f=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS');i=np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS')
        self.lib.spu_distances.argtypes=[f,ct.c_int,i,f,f,ct.c_int,f,ct.c_int,f]
    def distance(self,frames,kinds,dims,offsets,points):
        frames=np.ascontiguousarray(frames,float);points=np.ascontiguousarray(points,float).reshape(-1,3)
        kinds=np.ascontiguousarray(kinds,np.int32);dims=np.ascontiguousarray(dims,float);offsets=np.ascontiguousarray(offsets,float)
        out=np.empty(len(points))
        if self.lib.spu_distances(frames,len(frames),kinds,dims,offsets,len(kinds),points,len(points),out):raise RuntimeError(self.lib.spu_error().decode())
        return out

def shapes():
    from a1_oracle import origin
    result={}
    for link in ET.parse(F0_SOURCE/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf').findall('link'):
        name=link.get('name')
        if name not in LINKS:continue
        kind=[];dims=[];offset=[]
        for collision in link.findall('collision'):
            geometry=collision.find('geometry');box=geometry.find('box');cylinder=geometry.find('cylinder');sphere=geometry.find('sphere')
            if box is not None:kind.append(0);dims.append(np.fromstring(box.get('size'),sep=' '))
            elif cylinder is not None:kind.append(1);dims.append([float(cylinder.get('radius')),float(cylinder.get('length')),0.])
            elif sphere is not None:kind.append(2);dims.append([float(sphere.get('radius')),0.,0.])
            else:raise RuntimeError('Unregistered collision primitive')
            offset.append(origin(collision.find('origin')))
        result[name]=(np.asarray(kind,np.int32),np.asarray(dims,float),np.asarray(offset,float))
    if set(result)!=set(LINKS):raise RuntimeError('Incomplete filled collision geometry')
    return result

def swept(actual,frames,q21,aligned,qfamily):
    global SHAPES,ENGINE
    if SHAPES is None:SHAPES=shapes();ENGINE=PrimitiveUnion()
    p21=original.ORACLE.transforms(q21);pfamily=original.ORACLE.transforms(qfamily)
    sampled=np.zeros((len(actual),7,2));solid=np.zeros_like(sampled);joint=np.zeros(7)
    for j,link in enumerate(LINKS):
        scale=original.LEVER[j];k21=min(8,len(q21));kf=min(8,len(qfamily))
        _,i=cKDTree(q21*scale).query(actual*scale,k=k21,eps=0.);i=np.asarray(i).reshape(len(actual),k21)
        poses=np.concatenate((q21[i],aligned[:,None,:]),axis=1)
        solid[:,j,0],_=original.link_witness_error(link,actual,frames,poses)
        _,i=cKDTree(qfamily*scale).query(actual*scale,k=kf,eps=0.);i=np.asarray(i).reshape(len(actual),kf)
        poses=np.concatenate((qfamily[i],poses),axis=1)
        solid[:,j,1],selected=original.link_witness_error(link,actual,frames,poses)
        joint=np.maximum(joint,abs(actual-selected).max(axis=0))
        points=np.vstack([p['points']for p in original.PARTS if p['link']==link]);truth=original.world(frames[link],points)
        for family,pred in enumerate((p21,pfamily)):
            distance=ENGINE.distance(pred[link],*SHAPES[link],truth.reshape(-1,3))
            sampled[:,j,family]=distance.reshape(len(actual),len(points)).max(axis=1)
    if np.any(sampled[:,:,1]>sampled[:,:,0]+1e-12)or np.any(solid[:,:,1]>solid[:,:,0]+1e-12):raise RuntimeError('Filled delay union did not contain21ms')
    return sampled,solid,joint

def install():
    namespace=TMP/'filled_union_namespace';namespace.mkdir(exist_ok=True)
    for name,target in [('TB3',OUT/'TB3'),('TB_D2',FILLED)]:
        link=namespace/name
        if not link.exists():link.symlink_to(target,target_is_directory=True)
        if link.resolve()!=target.resolve():raise RuntimeError('Diagnostic namespace target changed')
    original.OUT=namespace;original.swept=swept;save_original=original.save
    def recorded(path,value):
        if isinstance(value,dict)and 'trial_max_error_m'in value:
            value=dict(value,metric_order=METRICS,filled_execution_sha256=sha(__file__),filled_native_build_sha256=sha(FILLED/'native_build.json'))
        return save_original(path,value)
    original.save=recorded

def geometry_checks():
    build();engine=PrimitiveUnion();rng=np.random.RandomState(2026120652);rows=[]
    frames=np.repeat(np.eye(4)[None],2,axis=0);frames[:,0,3]=[-2.,2.]
    gap=engine.distance(frames,[0],[[2.,2.,2.]],[np.eye(4)],[[0,0,0],[-2,0,0],[2,0,0]])
    if not np.array_equal(gap,[1.,0.,0.]):raise RuntimeError('Union became a convex hull or surface cloud')
    for kind,dims in [(0,[.3,.2,.5]),(1,[.12,.4,0]),(2,[.15,0,0])]:
        frames=np.repeat(np.eye(4)[None],11,axis=0);angles=rng.uniform(-3,3,11)
        for f,a in zip(frames,angles):f[:3,:3]=[[np.cos(a),-np.sin(a),0],[np.sin(a),np.cos(a),0],[0,0,1]]
        frames[:,:3,3]=rng.uniform(-.3,.3,(11,3));points=rng.uniform(-.6,.6,(400,3))
        offset=np.eye(4);angle=.4;offset[:3,:3]=[[np.cos(angle),0,np.sin(angle)],[0,1,0],[-np.sin(angle),0,np.cos(angle)]];offset[:3,3]=[.13,-.07,.02]
        combined=frames@offset;local=np.einsum('nij,nmj->nmi',combined[:,:3,:3].transpose(0,2,1),points[None]-combined[:,:3,3,None].transpose(0,2,1))
        if kind==0:expected=np.linalg.norm(np.maximum(abs(local)-np.asarray(dims)/2,0),axis=2).min(axis=0)
        elif kind==1:expected=np.hypot(np.maximum(np.linalg.norm(local[:,:,:2],axis=2)-dims[0],0),np.maximum(abs(local[:,:,2])-dims[1]/2,0)).min(axis=0)
        else:expected=np.maximum(np.linalg.norm(local,axis=2)-dims[0],0).min(axis=0)
        got=engine.distance(frames,[kind],[dims],[offset],points);difference=float(abs(got-expected).max())
        if difference>2e-12:raise RuntimeError('Filled primitive BVH differs from independent exhaustive formula')
        rows.append(dict(kind=kind,poses=11,points=400,maximum_difference_m=difference))
    save(FILLED/'geometry_checks.json',dict(passed=True,rows=rows,gap_not_convexified=True,source_sha256=sha(__file__),native_build_sha256=sha(FILLED/'native_build.json')))
    install();items=original.dd.entries();_,original.DELAYS=original.measured_delays(items)
    for item in items:
        cached=FILLED/'trials'/(item['id']+'.json')
        if item['id']in('V4_0452','boundary_0197')and cached.exists():
            row=json.loads(cached.read_text())
            if row.get('filled_execution_sha256')!=sha(__file__)or row.get('filled_native_build_sha256')!=sha(FILLED/'native_build.json'):
                raise RuntimeError('Archive the previous diagnostic revision before checking changed filled geometry')
    got=original.group([i for i in items if i['id']in('V4_0452','boundary_0197')]);checks=[]
    for row in got:
        old=json.loads((OUT/'TB_D2/trials'/(row['id']+'.json')).read_text());a=np.asarray(row['trial_max_error_m']);b=np.asarray(old['trial_max_error_m'])
        if not np.array_equal(a[:,[0,2,4]],b[:,[0,2,4]])or not np.array_equal(row['joint_common_sweep_witness_error_rad'],old['joint_common_sweep_witness_error_rad']):raise RuntimeError('Filled distance adapter changed original prediction/witness bounds')
        if np.any(a[:,[1,3]]>b[:,[1,3]]+1e-12):raise RuntimeError('Filled union distance exceeds its support-cloud superset bound')
        checks.append(dict(id=row['id'],whole_body_witness_bitwise_unchanged=True,joint_witness_bitwise_unchanged=True,filled_distance_not_above_point_cloud=True,wall_s=row['wall_s']))
    save(FILLED/'counterexample_checks.json',dict(passed=True,rows=checks,source_sha256=sha(__file__),native_build_sha256=sha(FILLED/'native_build.json'),new_physical_trials=0))
    print('Filled primitive geometry and fixed counterexample checks PASS',checks,flush=True)

def run():
    checks=json.loads((FILLED/'counterexample_checks.json').read_text())
    build()
    if not checks['passed']or checks['source_sha256']!=sha(__file__)or checks['native_build_sha256']!=sha(FILLED/'native_build.json'):raise RuntimeError('Current filled geometry checks required')
    install();items=original.dd.entries();latencies,original.DELAYS=original.measured_delays(items)
    with np.load(OUT/'TB3/development.npz')as z:lever=z['lever_m'].copy()
    oldtables={name:sha(OUT/'TB3/methods'/name/'parameters.json')for name in('M-A','M-B','M-C')}
    registered={r['method']:r['parameter_sha256']for r in json.loads((OUT/'TB3/CV/summary.json').read_text())['rows']}
    if oldtables!=registered:raise RuntimeError('Frozen TB3 candidate tables differ from their original CV receipts')
    registration=dict(source_sha256=sha(__file__),canonical_witness_source_sha256=sha(original.__file__),native_build_sha256=sha(FILLED/'native_build.json'),
        physical_trials=2424,new_physical_trials=0,latencies_ns=original.DELAYS,measured_latency_min_max_ns=[min(latencies),max(latencies)],
        metrics=METRICS,actual_material_supports='Original box vertices,128-point cylinder rings and six sphere directions; actual1ms pre/post positions at all retained state ages0–50ms.',
        predicted_set='Filled boxes/cylinders/spheres for every original1ms predicted pose, all parts of the same link. Analytic point distance and a conservative BVH; no predicted surface-cloud distance.',
        continuous_sweep_note='Finite predicted-pose union distances upper-bound distance to the continuous predicted sweep. For sampled actual material points the lower bound is max(0,d_finite-rho), rho=0.5ms*2rad/s*sum(global joint levers). Whole-primitive common-pose witness separately upper-bounds the entire actual solid.',
        interpolation_pad_m=(lever.sum(axis=1)*.001).tolist(),p99_definition='99th percentile of per-trial maximum across physical1ms pre/post positions and retained state ages.',
        fitting_statistic='Original conservative whole-primitive delay-family witness upper for M-A; original per-link common whole-pose joint residuals for M-C. Not sparse-point residuals.',
        original_tables_sha256=oldtables,qualified=False,V5=False,production_parameters_modified=False)
    path=FILLED/'registration.json'
    if path.exists():
        if json.loads(path.read_text())!=registration:raise RuntimeError('Filled diagnostic definition changed after start')
    else:save(path,registration)
    grouped={}
    for item in items:
        target=FILLED/'trials'/(item['id']+'.json')
        if target.exists()and json.loads(target.read_text()).get('filled_execution_sha256')!=sha(__file__):raise RuntimeError('Filled diagnostic cache source changed')
        row=json.loads(item['file'].read_text());key='boundary'if item['cohort']=='boundary'else row['session'];grouped.setdefault(key,[]).append(item)
    with multiprocessing.get_context('fork').Pool(4)as pool:rows=[r for batch in pool.map(original.group,list(grouped.values()))for r in batch]
    byid={r['id']:r for r in rows};rows=[byid[i['id']]for i in items];values=np.asarray([r['trial_max_error_m']for r in rows]);v=np.asarray([r['material_source_speed_mps']for r in rows]);jv=np.asarray([r['joint_origin_abs_velocity_rad_s']for r in rows]);je=np.asarray([r['joint_common_sweep_witness_error_rad']for r in rows]);rule=json.loads((OUT/'TB3/preregistration.json').read_text());table=[]
    for j,link in enumerate(LINKS):
        bands=indices(v[:,j],rule['material_speed_upper_mps'])
        for band in sorted(set(bands.tolist())):
            a=values[bands==band,j,:]*1000;table.append(dict(link=link,speed_upper_mps=rule['material_speed_upper_mps'][band],trials=len(a),maximum_mm=a.max(axis=0).tolist(),p99_trial_max_mm=np.percentile(a,99,axis=0).tolist(),continuous_sampled_point_pad_mm=1000*registration['interpolation_pad_m'][j]))
    for method in('M-A','M-C'):
        model=fit(method,v,values[:,:,4],jv,je,lever,rule);model.update(qualified=False,diagnostic_only=True,development_trials=2424,delay_family_ns=original.DELAYS,registration_sha256=sha(path),metric='Conservative whole-primitive delay-family witness upper; no new validation or production use.')
        save(OUT/'TB_D2/methods'/method/'parameters.json',model)
    if any(sha(OUT/'TB3/methods'/name/'parameters.json')!=wanted for name,wanted in oldtables.items()):raise RuntimeError('Existing TB3 table changed')
    save(FILLED/'error_tables.json',dict(trials=2424,metric_order=METRICS,rows=table,registration_sha256=sha(path),original_tables_unchanged=True,qualified=False))
    print('Filled union2424 diagnostics and two conservative fits complete; no release',flush=True)

if __name__=='__main__':
    with allocation('Round25 read-only filled collision-primitive sweep diagnostics'):
        geometry_checks()if '--check'in sys.argv else run()

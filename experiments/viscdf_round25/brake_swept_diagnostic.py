"""Read-only stop-sweep diagnostics; never a new qualified brake model.

Report exact distances on the existing1ms/material support sample sets AND a
separate conservative whole-primitive witness bound. A sparse support cloud
is not mislabeled as a continuous solid Hausdorff certificate. Diagnostic M-A
uses the whole-primitive upper bound; M-C uses residuals to common real poses
from that same delay-family, never independently spliced joint minima.
"""
import ast,gc,itertools,math,multiprocessing,sys
from xml.etree import ElementTree as ET
import numpy as np
from round25_common import *
import development_data as dd
from fit_methods import fit,indices
from tb1_materials import differences,interpolate
from scipy.spatial import cKDTree

ORACLE=None;PARTS=None;LEVER=None;DELAYS=None

def material_supports():
    from a1_oracle import origin
    # Reuse the exact original pure geometry function without importing the
    # unrelated legacy module named common into this experiment namespace.
    path=WORKTREE/'experiments/viscdf_round23/stock_compare_score.py'
    function=next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef)and n.name=='materials')
    namespace=dict(F0_SOURCE=F0_SOURCE,ET=ET,origin=origin,np=np,itertools=itertools,math=math,LINKS=LINKS,sha=sha)
    exec(compile(ast.Module(body=[function],type_ignores=[]),str(path),'exec'),namespace)
    return namespace['materials']()

def world(frame,points):
    return np.einsum('nij,pj->npi',frame[:,:3,:3],points)+frame[:,:3,3][:,None,:]

def link_witness_error(link,actual,frames,poses):
    """For every actual body choose one real predicted body covering it best.

    Candidate poses are nearest in the fixed upstream-lever joint metric,
    plus the original corresponding-time pose. Each returned distance is an
    upper bound for the actual solid's directed distance to the full sweep.
    """
    count,k=poses.shape[:2];pred=ORACLE.transforms(poses.reshape(-1,7))[link]
    truth=np.repeat(frames[link],k,axis=0);rotation=pred[:,:3,:3]-truth[:,:3,:3];translation=pred[:,:3,3]-truth[:,:3,3]
    bound=np.zeros(len(pred));operator=None
    for part in[p for p in PARTS if p['link']==link]:
        delta=np.einsum('nij,pj->npi',rotation,part['points'])+translation[:,None,:]
        value=np.linalg.norm(delta,axis=2).max(axis=1)
        if part['cover']:
            if operator is None:operator=np.linalg.svd(rotation,compute_uv=False)[:,0]
            value+=operator*part['cover']
        bound=np.maximum(bound,value)
    bound=np.nextafter(bound.reshape(count,k),np.inf);choice=np.argmin(bound,axis=1)
    return bound[np.arange(count),choice],poses[np.arange(count),choice]

def swept(actual,frames,q21,aligned,qfamily):
    p21=ORACLE.transforms(q21);pfamily=ORACLE.transforms(qfamily)
    sampled=np.zeros((len(actual),7,2));solid=np.zeros_like(sampled);joint=np.zeros(7)
    for j,link in enumerate(LINKS):
        points=np.vstack([p['points']for p in PARTS if p['link']==link]);a=world(frames[link],points)
        for family,pred in enumerate((p21,pfamily)):
            cloud=world(pred[link],points).reshape(-1,3);tree=cKDTree(cloud)
            distance,_=tree.query(a.reshape(-1,3),k=1,eps=0.)
            sampled[:,j,family]=distance.reshape(len(actual),len(points)).max(axis=1)
            del tree,cloud,distance
        scale=LEVER[j];k21=min(8,len(q21));kf=min(8,len(qfamily))
        _,i=cKDTree(q21*scale).query(actual*scale,k=k21,eps=0.)
        i=np.asarray(i).reshape(len(actual),k21);poses=np.concatenate((q21[i],aligned[:,None,:]),axis=1)
        solid[:,j,0],_=link_witness_error(link,actual,frames,poses)
        _,i=cKDTree(qfamily*scale).query(actual*scale,k=kf,eps=0.)
        i=np.asarray(i).reshape(len(actual),kf);poses=np.concatenate((qfamily[i],poses),axis=1)
        solid[:,j,1],selected=link_witness_error(link,actual,frames,poses)
        # For each link the residual uses ONE existing whole-robot pose. The
        # global joint envelope covers all those per-link witnesses.
        joint=np.maximum(joint,abs(actual-selected).max(axis=0))
    if np.any(sampled[:,:,1]>sampled[:,:,0]+1e-12)or np.any(solid[:,:,1]>solid[:,:,0]+1e-12):raise RuntimeError('Delay union did not contain the21ms prediction')
    return sampled,solid,joint

def measured_delays(items):
    values=[]
    for item in items:
        row=json.loads(item['file'].read_text())
        if item['cohort']=='boundary':
            with np.load(Path(row['trial'])/'emitters.npz')as z:e=z['rows'].copy()
            t=row['cleanup_input']['decision_ns'];limiter=e[(e['stage']==3)&(e['kind']==2)&(e['sim']>=t)]
            brake=e[(e['stage']==7)&(e['kind']==2)&(e['sim']>=t)]
            if not len(limiter):raise RuntimeError('Boundary has no actual limiter brake')
            brake=brake[brake['begin']>=limiter['begin'].min()]
            if not len(brake):raise RuntimeError('Boundary has no derived writeSim brake')
            value=max(0,int(brake['sim'].min())-t)
        else:value=int(json.loads(item['speed'].read_text())['latency']['decision_to_decelerated_sim_ns'])
        if value<0 or value>21_000_000:raise RuntimeError('Actual delay outside fixed21ms model')
        values.append(value)
    low=min(values);delays=list(range(low,21_000_001,1_000_000))
    if delays[-1]!=21_000_000:delays.append(21_000_000)
    return values,delays

def group(items):
    global ORACLE,PARTS,LEVER
    from a1_oracle import Oracle
    ORACLE=Oracle();PARTS,_=material_supports()
    with np.load(OUT/'TB3/development.npz')as z:LEVER=z['lever_m'].copy()
    # Restored archive duplicates have worker-private paths; original physical
    # streams and their compressed archive receipts are never overwritten.
    dd.TMP=TMP/'TB_D2_workers'/str(os.getpid());dd.TMP.mkdir(parents=True,exist_ok=True)
    class PinnedArchives(dd.Archives):
        def source(self,path):
            resolved=super().source(path);digest=sha(resolved)
            identity=self.registry.get(str(path),self.registry.get(str(Path(path).resolve())))
            if identity and digest!=identity['source_sha256']:raise RuntimeError('Retained physical/command stream changed')
            return resolved
    archives=PinnedArchives();session=None;session_key=None;motion=dd.Motion();results=[]
    try:
        for item in items:
            target=OUT/'TB_D2/trials'/(item['id']+'.json')
            if target.exists():
                cached=json.loads(target.read_text())
                if cached['source_sha256']!=sha(__file__)or cached['source_trial_sha256']!=sha(item['file']):raise RuntimeError('Diagnostic cached source changed')
                results.append(cached);continue
            row=json.loads(item['file'].read_text());old=json.loads((OUT/'TB3/development'/(item['id']+'.json')).read_text())
            if old['identity']['trial_sha256']!=sha(item['file'])or old['identity']['material_summary_sha256']!=sha(item['material']):raise RuntimeError('Original development inputs changed')
            decision=row['decision_ns']if item['cohort']!='boundary'else row['cleanup_input']['decision_ns']
            if item['cohort']=='boundary':
                inp=row['cleanup_input'];state=np.asarray(inp['state']);history=np.asarray(inp['history']);origins=[(state,history[:,0].astype(np.int64),history[:,1:])]
                packet=Path(row['trial'])/'cleanup_stop.npz'
                if sha(packet)!=row['cleanup_physical_sha256']:raise RuntimeError('Boundary physics packet changed')
                with np.load(packet)as z:physical=z['physics'].copy()
                t=np.column_stack((physical['ns']-1_000_000,physical['ns'])).reshape(-1)
                q=np.stack((physical['state'][:,:7],physical['state'][:,14:21]),axis=1).reshape(-1,7);keep=t>=decision;t=t[keep];q=q[keep]
            else:
                if session_key!=row['session']:
                    if session is not None:session.close();archives.clear();gc.collect()
                    session=dd.ReadOnlySession(row['session'],archives);session_key=row['session']
                t,q,_,contacts=session.observed(decision,row['end_ns'])
                if contacts:raise RuntimeError('Unexpected retained contact')
                if sha(row['raw'])!=row['raw_sha256']:raise RuntimeError('Measured-state packet changed')
                with np.load(row['raw'])as z:states=z['joint'].copy()
                first=np.asarray(row['state_at_decision']);states=states[(states[:,0]>=decision-50_000_000)&(states[:,0]<=decision)]
                states=np.vstack((first,states[states[:,0]!=first[0]]));origins=[]
                for i,state in enumerate(states):
                    ht,hv=session.known_history(row,**({}if i==0 else dict(state_ns=int(state[0]))));origins.append((state,ht,hv))
            actual,inverse=np.unique(q,axis=0,return_inverse=True);frames=ORACLE.transforms(actual)
            maxima=np.zeros((7,5));joint=np.zeros(7);ages=[];began=time.monotonic_ns()
            for state,ht,hv in origins:
                age=decision-int(state[0]);ages.append(age)
                if not 0<=age<=50_000_000:raise RuntimeError('Unregistered state age')
                predictions=[motion.predict(state[1:8],state[8:15],int(state[0]),decision,ht,hv,latency_ns=ell)for ell in DELAYS]
                p21=predictions[-1];aligned=interpolate(p21['times_ns'],p21['q'],t)
                # Equal actual poses at different times can have different
                # corresponding-time errors; calculate type1 before dedup.
                first=differences(ORACLE,PARTS,aligned,q).max(axis=0)
                representative=np.zeros((len(actual),7))
                for a in range(len(actual)):representative[a]=aligned[np.flatnonzero(inverse==a)[0]]
                q21=np.unique(p21['q'],axis=0);family=np.unique(np.vstack([p['q']for p in predictions]),axis=0)
                samples,bounds,residual=swept(actual,frames,q21,representative,family)
                values=np.column_stack((first,samples[:,:,0].max(axis=0),bounds[:,:,0].max(axis=0),samples[:,:,1].max(axis=0),bounds[:,:,1].max(axis=0)))
                maxima=np.maximum(maxima,values);joint=np.maximum(joint,residual)
            record=dict(id=item['id'],cohort=item['cohort'],source_trial_sha256=sha(item['file']),
                trial_max_error_m=maxima.tolist(),joint_common_sweep_witness_error_rad=joint.tolist(),
                material_source_speed_mps=old['material_source_speed_mps'],joint_origin_abs_velocity_rad_s=old['joint_origin_abs_velocity_rad_s'],
                original_TB3_corresponding_error_m=old['material_max_error_m'],state_ages_ns=ages,
                physical1ms_pre_post_positions=len(q),unique_actual_configurations=len(actual),wall_s=(time.monotonic_ns()-began)/1e9,
                metric_order=['same_time_whole_primitive_upper','L21_support_cloud_distance','L21_whole_primitive_witness_upper','delay_union_support_cloud_distance','delay_union_whole_primitive_witness_upper'],
                predictor_sha256=sha(WORKTREE/'src/care_confidence_map/include/care_confidence_map/tb1_motion.hpp'),source_sha256=sha(__file__))
            save(target,record);results.append(record)
            print('TB-D2',item['id'],'done',len(results),'e3_upper_mm',float(maxima[:,4].max()*1000),flush=True)
    finally:
        if session is not None:session.close()
        archives.clear()
    return results

def run(smoke=False):
    global DELAYS,LEVER
    items=dd.entries();latency,DELAYS=measured_delays(items)
    with np.load(OUT/'TB3/development.npz')as z:LEVER=z['lever_m'].copy()
    rule=json.loads((OUT/'TB3/preregistration.json').read_text());parameters={m:sha(OUT/'TB3/methods'/m/'parameters.json')for m in('M-A','M-B','M-C')}
    registration=dict(source_sha256=sha(__file__),authority_sha256=sha(OUT/'authorization_updates/round25_continuation.json'),
        trials=2424,new_physical_trials=0,latencies_ns=DELAYS,measured_latency_min_max_ns=[min(latency),max(latency)],
        predictor_sha256=sha(WORKTREE/'src/care_confidence_map/include/care_confidence_map/tb1_motion.hpp'),original_tables_sha256=parameters,
        development_dataset_sha256=sha(OUT/'TB3/development.npz'),collision_urdf_sha256=sha(F0_SOURCE/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf'),
        oracle_source_sha256=sha(WORKTREE/'experiments/viscdf_round23/a1_oracle.py'),material_support_source_sha256=sha(WORKTREE/'experiments/viscdf_round23/stock_compare_score.py'),
        nearest_support_queries='Exact KDTree eps0 on the original collision-material supports over every1ms predicted pose; these are discrete-set distances, not exact solid Hausdorff distances.',
        solid_upper='For every actual body, use up to8 upstream-lever nearest real21ms poses plus corresponding-time pose; union adds up to8 nearest real delay-family poses. Original affine primitive displacement+angular cover bounds cover the entire solid. No new body or dynamics model.',
        M_A_fit='Use type3 conservative whole-primitive upper bound; original speed bins, factor1.2 and monotonic rule.',
        M_C_fit='Joint residuals to each link chosen COMMON whole-robot pose; take global per-joint maxima across all such real witnesses, then original joint-bin factor1.2/lever composition. Never splice independently nearest joint values.',
        p99_definition='99th percentile of per-trial maximum over all physical1ms pre/post poses and retained state ages; not a pooled time-sample percentile.',
        qualification=False,V5=False,production_parameters_modified=False)
    path=OUT/'TB_D2/registration.json'
    if path.exists():
        if json.loads(path.read_text())!=registration:raise RuntimeError('Diagnostic definition changed after start')
    else:save(path,registration)
    if smoke:items=[i for i in items if i['id']in('V4_0452','boundary_0197')]
    grouped={}
    for item in items:
        row=json.loads(item['file'].read_text());key='boundary'if item['cohort']=='boundary'else row['session'];grouped.setdefault(key,[]).append(item)
    with multiprocessing.get_context('fork').Pool(4)as pool:allrows=[r for batch in pool.map(group,list(grouped.values()))for r in batch]
    if smoke:
        if len(allrows)!=2:raise RuntimeError('Missing fixed counterexample smoke inputs')
        save(OUT/'TB_D2/smoke.json',dict(rows=allrows,passed=True,source_sha256=sha(__file__),new_physical_trials=0))
        return
    byid={r['id']:r for r in allrows};allrows=[byid[i['id']]for i in items]
    v=np.asarray([r['material_source_speed_mps']for r in allrows]);joint_v=np.asarray([r['joint_origin_abs_velocity_rad_s']for r in allrows]);errors=np.asarray([r['trial_max_error_m']for r in allrows]);joint=np.asarray([r['joint_common_sweep_witness_error_rad']for r in allrows]);tables=[]
    for j,link in enumerate(LINKS):
        bands=indices(v[:,j],rule['material_speed_upper_mps'])
        for band in sorted(set(bands.tolist())):
            subset=errors[bands==band,j,:]*1000
            tables.append(dict(link=link,speed_upper_mps=rule['material_speed_upper_mps'][band],trials=len(subset),maximum_mm=subset.max(axis=0).tolist(),p99_trial_max_mm=np.percentile(subset,99,axis=0).tolist()))
    for method in('M-A','M-C'):
        model=fit(method,v,errors[:,:,4],joint_v,joint,LEVER,rule)
        model.update(qualified=False,diagnostic_only=True,development_trials=2424,delay_family_ns=DELAYS,registration_sha256=sha(path),
            metric='Conservative whole-primitive delay-family witness upper; not a newly validated monitor model')
        save(OUT/'TB_D2/methods'/method/'parameters.json',model)
    if any(sha(OUT/'TB3/methods'/m/'parameters.json')!=wanted for m,wanted in parameters.items()):raise RuntimeError('Existing table changed')
    save(OUT/'TB_D2/error_tables.json',dict(trials=2424,rows=tables,metric_order=allrows[0]['metric_order'],registration_sha256=sha(path),qualified=False,original_tables_unchanged=True))
    print('TB-D22424 read-only summaries complete; two diagnostic fits, no release',flush=True)

if __name__=='__main__':
    with allocation('Round25 read-only2424 stop-sweep diagnostics'):run('--smoke' in sys.argv)

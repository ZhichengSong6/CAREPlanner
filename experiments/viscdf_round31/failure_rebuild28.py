"""Recompute the retained F0L failure's measured progress without ray/model calls."""
import ast,csv,io,re,types,zipfile,xml.etree.ElementTree as ET
import numpy as np
from round26_common import *

def run(pkg,failed,packet,pool):
    source=pkg.source(WORKTREE/'experiments/viscdf_round31/a1_oracle.py');tree=ast.parse(source.read_text())
    origin=next(n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name=='origin')
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef)and n.name=='Oracle')
    transform=next(n for n in cls.body if isinstance(n,ast.FunctionDef)and n.name=='transforms')
    scope=dict(np=np,JOINTS=JOINTS,FRAMES=['EE_link'])
    exec(compile(ast.Module(body=[origin,transform],type_ignores=[]),str(source),'exec'),scope)
    candidates=[base/'src/arm_description/urdf'/name for base in(F0_SOURCE,FROZEN_AVX)
        for name in('Arm.urdf','Arm_with_self_filter_collision.urdf')]
    urdf=next((p for p in candidates if p.exists()and sha(p)==failed['URDF_sha256']),None)
    if urdf is None:raise RuntimeError('Original progress-analysis URDF absent')
    pkg.source(urdf);xml=ET.parse(urdf).getroot();robot=types.SimpleNamespace(parts=[],parents={j.find('child').get('link'):j for j in xml.findall('joint')})
    dtype=np.dtype([('ns','<i8'),('states','<f8',28),('contacts','<u4')])
    with zipfile.ZipFile(packet)as z:
        result=json.loads(z.read('window/result.json'));lo=result['clock']['arm_clock_ns']
        phy=np.frombuffer(z.read('window/physics.bin'),dtype=dtype);phy=phy[(phy['ns']>=lo)&(phy['ns']<=lo+60_000_000_000)]
        # Reproduce the accepted diagnostic's pre-update state at each stored
        # tick. Post-update q is also retained, but reaches the same minimum
        # one sample earlier; do not silently mix these two sample phases.
        q=np.ascontiguousarray(phy['states'][:,:7]);seconds=(phy['ns']-lo)*1e-9
        goal=np.asarray(json.loads(pool.read_text())['cases'][int(result['case'])]['goal_position'])
        error=np.linalg.norm(scope['transforms'](robot,q)['EE_link'][:,:3,3]-goal,axis=1)
        final_pose=scope['transforms'](robot,np.ascontiguousarray(phy['states'][-1:,14:21]))['EE_link'][0,:3,3]
        final_error=float(np.linalg.norm(final_pose-goal))
        best=error[0];last=0.
        for t,d in zip(seconds,error):
            if d<=best-.001:best=d;last=float(t)
        index=int(np.argmin(error));holds=[]
        for row in csv.DictReader(io.StringIO(z.read('native/local_planner_summary.csv').decode())):
            text=','.join([row.get('field.data','')]+row.get(None,[]));fields=dict(re.findall(r'([A-Za-z0-9_]+)=([^\s]+)',text))
            if fields.get('event')=='repair_candidate_replacement_exhausted_hold':
                holds.append(dict(time_s=(int(row['%time'])-lo)*1e-9,fields=fields))
    actual=dict(d_min_mm=result['d_min_m']*1000,contacts=int(np.count_nonzero(phy['contacts'])),
        continuations=result['original_continuations'],final_distance_cm=final_error*100,last_progress_1mm_s=last,
        exact_best_position_error_cm=float(error[index]*100),exact_best_time_s=float(seconds[index]))
    differences={k:dict(actual=v,original=failed[k])for k,v in actual.items()if not np.isclose(v,failed[k],rtol=0,atol=1e-8)}
    if len(holds)!=len(failed['hold_events'])or any(abs(a['time_s']-b['time_s'])>1e-9 or a['fields']!=b['fields']for a,b in zip(holds,failed['hold_events'])):
        differences['hold_events']=dict(actual=len(holds),original=len(failed['hold_events']))
    if differences:
        save(OUT/'PKG/v1/failure_rebuild_differences.json',differences)
        raise RuntimeError('Retained F0L failure recomputation differs: '+str(differences))
    return dict(tag=failed['tag'],classification=failed['classification'],stop_reason=failed['stop_reason'],
        **actual,hold_events=holds,source_packet_sha256=sha(packet),URDF_sha256=sha(urdf),
        no_ray_or_model_call=True,all_progress_and_hold_fields_recomputed=True,
        progress_sample_phase='Stored physics pre-update q, no timestamp shift',final_distance_sample_phase='Last end-of-window physics post-update q',
        hold_time_source='Original CSV receive stamp; embedded planner-query stamp retained separately in fields')

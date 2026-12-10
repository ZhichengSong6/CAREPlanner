"""Native final-batch replay against actual F1 proposal geometry and gradients."""
import argparse,subprocess,shlex
import numpy as np
from common31 import *
HERE=Path(__file__).resolve().parent

def build():
    root=TMP/'F1';compiled=json.loads((OUT/'F1/compiled.json').read_text());source=HERE/'f1_metric_probe.cpp';binary=root/'native/f1_metric_probe'
    command=compiled['compile_commands'][0];at=command.index('-c');options=command[1:at]
    options=[p for p in options if p not in('-MMD','-MF',str(root/'objects/local_sparse_scp_planner_node.cpp.d'))]
    obj=root/'objects/f1_metric_probe.o';subprocess.run(['/usr/bin/c++',*options,'-c',str(source),'-o',str(obj)],check=True)
    old=compiled['link_command'];objects=[p for p in old if p.endswith('.o')];link=[p for p in old if p not in objects];link[1:1]=[str(obj),str(root/'objects/primitive_observation_guard.cpp.o')];link[link.index('-o')+1]=str(binary)
    subprocess.run([*link,'/opt/ros/noetic/lib/x86_64-linux-gnu/libhpp-fcl.so','-lcrypto','-pthread'],check=True,cwd=ROOT/'build/egocentric_arm_planner')
    save(OUT/'F1/metric_probe_build.json',dict(file=str(binary),sha256=sha(binary),source_sha256=sha(source),actual_guard_object_sha256=sha(root/'objects/primitive_observation_guard.cpp.o')))

def run():
    binary=TMP/'F1/native/f1_metric_probe';native=json.loads((OUT/'c/native_F0L_scope2.json').read_text());tree=Path(native['source_tree']);fk=tree/'src/arm_description/urdf/Arm.urdf';primitive=tree/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf'
    source=ROOT/'.runtime_tmp/c639g06023e1/baseline/fixed/runtime/outputs/cdf_model_ab/c639g06023e1_rejections.jsonl'
    examples=[]
    for line in source.open():
        r=json.loads(line)
        if r.get('malformed'):continue
        xyz=np.asarray(r['point_flat']).reshape(-1,3);q=np.asarray(r['q_linearization_flat']).reshape(-1,7)
        for j in r['occupied_violations']:
            examples.append((q[j],xyz[j],r['approx_body_clearance_m'][j]-.05*np.sqrt(3)/2))
        if len(examples)>=100:break
    examples=examples[:100];assert len(examples)>=30
    queries=[]
    for q,p,_ in examples:
        queries.append(np.r_[q,p])
        for j in range(7):
            delta=np.eye(7)[j]*1e-6;queries.extend((np.r_[q+delta,p],np.r_[q-delta,p]))
    payload=''.join(' '.join(map(str,v))+'\n'for v in queries)
    env=dict(os.environ,CARE_KNOWN_GROUND_ENABLED='false',CARE_VBC_WHOLE_VOXEL='false',LD_LIBRARY_PATH='/opt/ros/noetic/lib:/opt/ros/noetic/lib/x86_64-linux-gnu:'+str(ROOT/'.runtime_tmp/c629_build/frozen_recovered'))
    p=subprocess.run([str(binary),str(fk),str(primitive)],input=payload,text=True,capture_output=True,env=env,check=True)
    values=np.asarray([[float(t)for t in l.split()]for l in p.stdout.splitlines()]);assert values.shape==(15*len(examples),8)
    delta=[];grad=[]
    for i,(_,_,expected)in enumerate(examples):
        center=values[15*i];delta.append(abs(center[0]-expected));fd=np.array([(values[15*i+1+2*j,0]-values[15*i+2+2*j,0])/2e-6 for j in range(7)]);grad.append(float(abs(fd-center[1:]).max()))
    result=dict(qualified=max(delta)<2e-6 and max(grad)<2e-4,rows=len(examples),maximum_native_metric_difference_m=max(delta),maximum_gradient_difference=max(grad),native_unsafe_rows_also_rejected=all(values[15*i,0]<0 for i in range(len(examples))),capture_sha256=sha(source),probe_sha256=sha(binary),guard='same registered21 primitive bodies,50mm occupied-volume circumsphere,0mm margin',wall_ns=time.time_ns())
    save(OUT/'F1/checks/native_metric.json',result);print(json.dumps(result),flush=True);assert result['qualified']and result['native_unsafe_rows_also_rejected']
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['build','run']);a=p.parse_args();build()if a.action=='build'else run()

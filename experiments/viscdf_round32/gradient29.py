"""Both real7-joint and full(point3+joint7) input gradients, explicitly unit-tagged."""
import argparse
import numpy as np
from round26_common import *

def plan():
    value=dict(round=29,wall_ns=time.time_ns(),reason='The robot has7 joints;10 is the model full input dimension point3+joint7. Report both interpretations, eliminating the pending preference dependency without claiming user approval of a changed contract.',online_or_primary_protocol_changed=False,model_changed=False,union_output=True,inputs_source=str(OUT/'SPD/actual_targets.npz'),inputs_sha256=sha(OUT/'SPD/actual_targets.npz'),n=2000,repetitions=5,seed=2026112620,sample='Uniform without replacement among actual retained queries whose point and all7 joints are at least one perturbation step inside registered bounds; report eligibility count.',dimensions=[dict(name='joint7',variables='7 joint angles',units=['rad']*7,central_difference_evaluations=14),dict(name='input10',variables='point xyz followed by7 joint angles',units=['m']*3+['rad']*7,central_difference_evaluations=20)],step_point_m=.01,step_joint_rad=.01,neural='Actual V1 autograd of union output with respect to specified input leaves; no parameter gradients accumulated',O3='Actual EtP O3 all8 union binary label; complete central differences, no short circuit when zero',warmup=10,timing='CPU2,MKL deployment environment;5 repetitions; individual timings and gradients retained; nonzero means exact any(component!=0), no tolerance-selected rate.',interpretation='Nonzero fraction for a binary central difference is step-dependent, not a visibility accuracy or closed-loop gradient success metric.',source_sha256=sha(__file__))
    immutable(OUT/'SPD/gradient_plan29.json',value);print('GRADIENT_PREREG',sha(OUT/'SPD/gradient_plan29.json'),flush=True)

def measure():
    from speed29 import setup,summary
    contract=json.loads((OUT/'SPD/gradient_plan29.json').read_text())
    if sha(__file__)!=contract['source_sha256']or sha(contract['inputs_source'])!=contract['inputs_sha256']:raise RuntimeError('Gradient source/input differs from preregistration')
    torch,oracle,Gain,model,runtime=setup();data=np.load(contract['inputs_source']);q=data['q'];p=data['p'];world_ids=data['world_ids'];info=json.loads((OUT/'SPD/input_sources29.json').read_text());gains=[Gain(oracle,w)for w in info['worlds']]
    good=((q>=oracle.limits[:,0]+.01)&(q<=oracle.limits[:,1]-.01)).all(axis=1)&((p>=np.array([-.95,-.95,0])+.01)&(p<=np.array([.95,.95,1.15])-.01)).all(axis=1)
    eligible=np.flatnonzero(good)
    if len(eligible)<contract['n']:raise RuntimeError('Insufficient interior actual-query records; no silent resampling')
    indices=np.random.RandomState(contract['seed']).choice(eligible,contract['n'],replace=False);values=np.column_stack((p[indices],q[indices]));ids=world_ids[indices]
    np.savez_compressed(OUT/'SPD/gradient_inputs29.npz',inputs=values,world_ids=ids,actual_source_indices=indices)
    rows=[]
    for dimension in('joint7','input10'):
        dims=list(range(3,10))if dimension=='joint7'else list(range(10))
        def neural(j):
            if dimension=='input10':
                x=torch.tensor(values[j:j+1],dtype=torch.float32,requires_grad=True);return torch.autograd.grad(model(x)[:,0].sum(),x)[0]
            joints=torch.tensor(values[j:j+1,3:],dtype=torch.float32,requires_grad=True);point=torch.as_tensor(values[j:j+1,:3],dtype=torch.float32);x=torch.cat((point,joints),dim=1);return torch.autograd.grad(model(x)[:,0].sum(),joints)[0]
        def ray(j):
            answer=np.zeros(len(dims));gain=gains[int(ids[j])]
            for k,d in enumerate(dims):
                plus=values[j].copy();minus=values[j].copy();plus[d]+=.01;minus[d]-=.01
                a=float(gain.labels(plus[3:],plus[:3][None]).any());b=float(gain.labels(minus[3:],minus[:3][None]).any());answer[k]=(a-b)/.02
            return answer
        for name,call in [('V1_autograd',neural),('O3_central_difference',ray)]:
            target=OUT/'SPD/gradient_timings29'/(dimension+'_'+name+'.npz');target.parent.mkdir(exist_ok=True)
            if target.exists():rows.append(json.loads(target.with_suffix('.json').read_text()));continue
            for j in range(contract['warmup']):call(j)
            times=np.zeros((5,len(values)));gradients=np.zeros((5,len(values),len(dims)));began=time.time_ns()
            for repeat in range(5):
                for j in range(len(values)):
                    start=time.perf_counter_ns();answer=call(j);times[repeat,j]=(time.perf_counter_ns()-start)/1e6
                    a=answer.detach().numpy().reshape(-1)if name=='V1_autograd'else answer
                    if not np.isfinite(a).all():raise RuntimeError('Non-finite gradient')
                    gradients[repeat,j]=a
                    if(j+1)%500==0:print('GRADIENT',dimension,name,repeat+1,j+1,flush=True)
                np.savez_compressed(target.with_suffix('.checkpoint.npz'),milliseconds=times[:repeat+1],gradients=gradients[:repeat+1])
            np.savez_compressed(target,milliseconds=times,gradients=gradients)
            row=dict(dimension=dimension,method=name,variables=dims,units=['rad']*7 if dimension=='joint7'else['m']*3+['rad']*7,O3_evaluations_per_gradient=len(dims)*2 if name.startswith('O3')else None,summary=summary(times.ravel()),repetitions=[summary(v)for v in times],nonzero_fraction=float(np.any(gradients!=0,axis=2).mean()),nonzero_by_repeat=np.any(gradients!=0,axis=2).mean(axis=1).tolist(),samples=len(values),start_wall_ns=began,end_wall_ns=time.time_ns(),raw_file=str(target),raw_sha256=sha(target))
            save(target.with_suffix('.json'),row);rows.append(row)
    save(OUT/'SPD/gradient_results29.json',dict(rows=rows,eligible_actual_records=len(eligible),selected_actual_records=len(indices),plan_sha256=sha(OUT/'SPD/gradient_plan29.json'),input_sha256=sha(OUT/'SPD/gradient_inputs29.npz'),both_dimension_interpretations_reported=True,no_online_or_primary_analysis_change=True))
    print('GRADIENT_COMPLETE',len(rows),'rows',flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('action',choices=['plan','measure']);args=a.parse_args()
    if args.action=='plan':plan()
    else:
        with allocation('Round29 dual-dimension gradient timing; CPU2,no Gazebo'):measure()

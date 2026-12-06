"""All three mandatory candidate CF diagnostics, even if no method qualifies."""
import ctypes as ct,importlib.util,sys
import numpy as np
from round25_common import *
from fit_methods import evaluate
sys.path.extend([str(WORKTREE/'experiments/viscdf_round24'),str(WORKTREE/'experiments/viscdf_round23'),str(ROOT/'.worktrees/online-planner-612/scripts'),str(ROOT/'.worktrees/online-planner-612/experiments/online_handoff_612')])

class Model:
    def __init__(self,method):
        path=OUT/'TB3/methods'/method/'parameters.json';self.model=json.loads(path.read_text());self.parameter_sha256=sha(path);self.unsupported_times=set()
        build=json.loads((OUT/'TB3/CF/build.json').read_text());self.binary_sha256=sha(build['file']);assert self.binary_sha256==build['sha256'];self.lib=ct.CDLL(build['file']);self.lib.tb3_error.restype=ct.c_char_p
        f=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS');i=np.ctypeslib.ndpointer(np.int64,flags='C_CONTIGUOUS');b=np.ctypeslib.ndpointer(np.uint8,flags='C_CONTIGUOUS')
        self.lib.tb3_init.argtypes=[ct.c_char_p]*5;self.lib.tb3_velocity.argtypes=[f,i,f,ct.c_int,ct.c_int64,f];self.lib.tb3_forecast.argtypes=[f,f,ct.c_int64,ct.c_int64,i,f,ct.c_int,b,f,f]
        init=OUT/'TB3/CF/geometry_initialization.json';primitive=F0_SOURCE/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf';mask=STUDY/'612_round11/b/phase_e_fixed_mount_voxels.json'
        if self.lib.tb3_init(*[s.encode()for s in(str(init),sha(init),str(primitive),str(primitive),str(mask))]):self.failure()
    def failure(self):raise RuntimeError(self.lib.tb3_error().decode())
    def evaluate(self,q,dq,state_ns,decision_ns,times,commands,states):
        q=np.ascontiguousarray(q,float);dq=np.ascontiguousarray(dq,float);times=np.ascontiguousarray(times,np.int64);commands=np.ascontiguousarray(commands,float);states=np.ascontiguousarray(states,np.uint8);velocity=np.empty(14)
        if self.lib.tb3_velocity(dq,times,commands,len(times),int(decision_ns),velocity):self.failure()
        errors=np.ascontiguousarray(evaluate(self.model,velocity[7:][None],velocity[:7][None])[0]);result=np.empty(23)
        if not np.isfinite(errors).all():
            self.unsupported_times.add(int(decision_ns));return dict(raw_lower_m=0.,tube_lower_m=0.,blocker_link_index=-1,blocker_point=[0.]*3,raw_budget_remaining=0,tube_budget_remaining=0,geometric_source_speed_upper_mps=velocity[7:].tolist(),unsupported_fail_closed=True,scope='Unsupported -> fail-closed; raw geometric distance unmeasured for this row.')
        if self.lib.tb3_forecast(q,dq,state_ns,decision_ns,times,commands,len(times),states,errors,result):self.failure()
        if not np.allclose(result[8:15],velocity[7:],rtol=0,atol=1e-12):raise RuntimeError('Native source velocity differs')
        return dict(raw_lower_m=float(result[0]),tube_lower_m=float(result[1]),blocker_link_index=int(result[2]),blocker_point=result[3:6].tolist(),raw_budget_remaining=int(result[6]),tube_budget_remaining=int(result[7]),geometric_source_speed_upper_mps=result[8:15].tolist(),tube_blocker_link_index=int(result[15]),tube_blocker_point=result[16:19].tolist(),tube_blocker_distance_m=float(result[19]),tube_blocker_required_m=float(result[20]),tube_origin_interval_pad_m=float(result[21]),tube_trajectory_time_s=float(result[22]))

def run(method,model_factory=Model,revision_root=None):
    spec=importlib.util.spec_from_file_location('_round25_cf_reader',WORKTREE/'experiments/viscdf_round23/cf_tb1.py');reader=importlib.util.module_from_spec(spec)
    text=Path(spec.origin).read_text().replace('worst=worst,input_alternatives=',"worst=worst,monitor_worst=min(values,key=lambda row:row['tube_lower_m']),input_alternatives=")
    exec(compile(text,str(spec.origin),'exec'),reader.__dict__)
    tags=reader.WINDOWS+reader.XG+reader.NEW;contexts={tag:reader.context(tag)for tag in tags};revision=(Path(revision_root)if revision_root else OUT/'TB3/CF')/method;revision.mkdir(parents=True,exist_ok=True)
    timing=revision/'windows/timing';timing.parent.mkdir(parents=True,exist_ok=True)
    if not timing.exists():timing.symlink_to(R23/'windows/timing',target_is_directory=True)
    from cf_history import install
    install(reader);reader.OUT=revision;reader.save=save;reader.context=lambda tag:contexts[tag]
    model=model_factory(method);delta=json.loads((R24/'CF_M_final/delay_bound.json').read_text())['delta_ns'];results=[]
    for tag in tags:
        folder=revision/'CF'/tag;folder.mkdir(parents=True,exist_ok=True);inputs=R23/'CF'/tag/'bag_inputs.npz';link=folder/'bag_inputs.npz'
        if not link.exists():link.symlink_to(inputs)
        target=folder/'result.json'
        if target.exists():
            result=json.loads(target.read_text())
            if result.get('TB3_method')==method and result['parameter_sha256']==model.parameter_sha256 and result.get('all_requested_samples_evaluated'):
                results.append(result);continue
        model.unsupported_times=set();result=reader.evaluate(tag,model,delta)
        if not result['all_requested_samples_evaluated']:raise RuntimeError('Incomplete CF input evaluation '+tag)
        unsupported={}
        for mode in result['modes']:
            samples=json.loads((folder/(mode['mode']+'_samples.json')).read_text());duration=sum(r['duration_s']for r in samples)
            unsupported[mode['mode']]=sum(r['duration_s']for r in samples if r['t_ns']in model.unsupported_times)/duration
        result.update(TB3_method=method,model_qualified=False,diagnostic_only=True,unsupported_fractions=unsupported,native_binary_sha256=model.binary_sha256,full_causal_pending21_history=True)
        save(target,result);results.append(result)
    totals={}
    for oldmode in('latest_published','published_before_t_minus_Delta'):
        n=duration=0.;brake=np.zeros(2);uns=0.
        for result in results:
            mode=next(r for r in result['modes']if r['mode']==('consumed'if result['tag']in reader.NEW else oldmode));dt=mode['duration_s'];duration+=dt;n+=1;brake+=dt*np.asarray(mode['tube_below_h_fraction_interval']);uns+=dt*result['unsupported_fractions'][mode['mode']]
        totals[oldmode]=dict(windows=int(n),duration_s=duration,brake_fraction_interval=(brake/duration).tolist(),unsupported_fraction=uns/duration)
    save(revision/'summary.json',dict(method=method,parameter_sha256=model.parameter_sha256,rows=results,combined=totals,qualified=False,diagnostic_only=True))
    print('TB3 CF',method,totals,flush=True)

if __name__=='__main__':
    with allocation('Round25 candidate CF '+sys.argv[1]):run(sys.argv[1])

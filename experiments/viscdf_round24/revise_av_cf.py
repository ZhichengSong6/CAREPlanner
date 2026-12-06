"""Posthoc AV CF with corrected candidate M; first-valid task results stay fixed.

Uses exact consumed-map inputs and full causal pending history. Writes a new
diagnostic tree only, never replaces an observed task result or a launch gate.
"""
import ctypes as ct,importlib.util,json,sys
import numpy as np
from round24_common import *
sys.path.extend([str(WORKTREE/'experiments/viscdf_round23'),str(ROOT/'.worktrees/online-planner-612/scripts'),str(ROOT/'.worktrees/online-planner-612/experiments/online_handoff_612')])

def run():
    from tb2_forecast import Forecast
    from cf_history import install
    revision=OUT/'CF_AV_corrected_M';rows=[]
    # The reused reader resolves clock alignment from OUT/windows/timing,
    # while every writable CF result must remain in this versioned tree.
    # Alias just the immutable timing input, never an output directory.
    timing=revision/'windows/timing';timing.parent.mkdir(parents=True,exist_ok=True)
    if not timing.exists():timing.symlink_to(OUT/'windows/timing',target_is_directory=True)
    if timing.resolve()!=(OUT/'windows/timing').resolve():raise RuntimeError('CF timing input alias differs')
    class Candidate(Forecast):
        def __init__(self):
            super().__init__('M','tb2_online');self.unsupported_times=set()
            f=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS');i=np.ctypeslib.ndpointer(np.int64,flags='C_CONTIGUOUS');self.library.tb2_monitor_velocity_bound.argtypes=[f,i,f,ct.c_int,ct.c_int64,f,f]
        def evaluate(self,q,dq,state_ns,decision_ns,times,commands,states):
            try:return super().evaluate(q,dq,state_ns,decision_ns,times,commands,states)
            except RuntimeError as exc:
                if not any(s in str(exc)for s in('unsupported error bin','speed outside measured error domain')):raise
                self.unsupported_times.add(int(decision_ns));out=np.empty(22);q,dq,times,commands=self.inputs(q,dq,times,commands)
                if self.library.tb2_monitor_velocity_bound(dq,times,commands,len(times),decision_ns,np.zeros(7),out):self.failure()
                return dict(raw_lower_m=0.,tube_lower_m=0.,blocker_link_index=-1,blocker_point=[0.,0.,0.],raw_budget_remaining=0,tube_budget_remaining=0,geometric_source_speed_upper_mps=out[7:14].tolist(),unsupported_fail_closed=True,reason=str(exc),scope='Fail-closed only; no geometric distance claimed for unsupported bins.')
    model=Candidate()
    for file in sorted((OUT/'windows').glob('c634av*/result.json')):
        original_sha=sha(file);result=json.loads(file.read_text());tag=result['tag'];destination=revision/'CF'/tag;destination.mkdir(parents=True,exist_ok=True)
        inputs=OUT/'CF'/tag/'bag_inputs.npz';link=destination/'bag_inputs.npz'
        if not link.exists():link.symlink_to(inputs)
        target=destination/'result.json'
        if target.exists():
            value=json.loads(target.read_text())
            if value['parameter_sha256']!=model.parameter_sha256 or value['original_task_result_sha256']!=original_sha:raise RuntimeError('Do not mix AV diagnostic revisions')
            rows.append(value);continue
        spec=importlib.util.spec_from_file_location('_AV_corrected_causal_reader',WORKTREE/'experiments/viscdf_round23/cf_tb1.py');reader=importlib.util.module_from_spec(spec)
        text=Path(spec.origin).read_text().replace('worst=worst,input_alternatives=',"worst=worst,monitor_worst=min(values,key=lambda row:row['tube_lower_m']),input_alternatives=")
        exec(compile(text,str(spec.origin),'exec'),reader.__dict__);install(reader);reader.OUT=revision;reader.NEW=[tag];reader.WINDOWS=[];reader.save=save
        def context(actual_tag):
            if actual_tag!=tag:raise RuntimeError('Unexpected AV context')
            summary=json.loads(Path(result['native_summary_path']).read_text());clock=result['clock'];start=clock['arm_clock_ns'];end=start+60_000_000_000
            if result['reached']:end=int(summary['benchmark_window']['start_ros_ns'])+round(summary['time_to_success_s']*1e9)
            save(destination/'native_case_summary.json',summary)
            return OUT/'windows'/tag,start,end,np.asarray(summary['goal_position']),clock
        reader.context=context;model.unsupported_times=set();value=reader.evaluate(tag,model,0)
        samples=json.loads((destination/'consumed_samples.json').read_text());duration=sum(r['duration_s']for r in samples)
        value.update(original_task_result_sha256=original_sha,model='Corrected candidate TB2-M, failed V4',diagnostic_only=True,current_model_qualified=False,native_binary_sha256=model.binary_sha256,full_causal_pending21_history=True,unsupported_fail_closed_fraction=sum(r['duration_s']for r in samples if r['t_ns']in model.unsupported_times)/duration,input_array_sha256=sha(inputs))
        if sha(file)!=original_sha:raise RuntimeError('Original first-valid task result changed')
        save(target,value);rows.append(value)
    if len(rows)!=18:raise RuntimeError('Need all18 first-valid AV windows')
    save(revision/'index.json',dict(windows=18,M_sha256=model.parameter_sha256,original_task_results_unchanged=True,diagnostic_only=True,model_qualified=False,rows=[dict(tag=r['tag'],modes=r['modes'],unsupported_fail_closed_fraction=r['unsupported_fail_closed_fraction'])for r in rows]))
    print('Corrected candidate AV CF18 complete; original task results unchanged',flush=True)

if __name__=='__main__':
    with allocation('Corrected candidate CF for all18 AV table rows'):run()

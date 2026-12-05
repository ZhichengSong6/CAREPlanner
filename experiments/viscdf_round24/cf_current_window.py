"""Current recorded window CF_M diagnostic, exact consumed snapshots only."""
import importlib.util,json,sys
import numpy as np
from round24_common import *

def run(tag):
    import rosbag
    folder=OUT/'windows'/tag;result=json.loads((folder/'result.json').read_text())
    raw=Path(result['raw_run_directory']);bag=raw/'geometry_observations.bag';destination=OUT/'CF'/tag;destination.mkdir(parents=True,exist_ok=True)
    if not (destination/'bag_inputs.npz').exists():
        from window_score import native_grids
        grids=native_grids(bag);commands=[];states=[]
        with rosbag.Bag(str(bag)) as b:
            for topic,m,t in b.read_messages(topics=['/care_arm/arm_group_velocity_controller/command_stamped','/care_arm/joint_states']):
                order=[m.name.index(j) for j in JOINTS];v=[m.velocity[j] for j in order]
                if topic.endswith('command_stamped'):commands.append([m.header.stamp.to_nsec(),*v])
                else:states.append([m.header.stamp.to_nsec(),*[m.position[j] for j in order],*v])
        np.savez_compressed(destination/'bag_inputs.npz',commands=np.asarray(commands,float),joint=np.asarray(states,float),grids=np.asarray([g[2] for g in grids]),grid_stamp_ns=np.asarray([g[0] for g in grids],np.int64))
        save(destination/'input_identity.json',dict(bag=str(bag),sha256=sha(bag),causal_source='Original producer stamps and actual emitter intervals; original bag retained until qualified retention conversion'))
    sys.path.append(str(WORKTREE/'experiments/viscdf_round23'))
    spec=importlib.util.spec_from_file_location('_round24_current_CF',WORKTREE/'experiments/viscdf_round23/cf_tb1.py');reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)
    reader.OUT=OUT;reader.NEW=[tag];reader.WINDOWS=[];reader.save=save
    def context(t):
        if t!=tag:raise RuntimeError('Unregistered current context')
        summary=json.loads(Path(result['native_summary_path']).read_text());clock=result['clock'];start=int(clock['arm_clock_ns'])
        end=int(summary['benchmark_window']['start_ros_ns'])+round(summary['time_to_success_s']*1e9) if result['reached'] else start+60_000_000_000
        save(destination/'native_case_summary.json',summary)
        return folder,start,end,np.asarray(summary['goal_position']),clock
    reader.context=context
    from tb2_forecast import Forecast
    final_reader=result['stack']in('F+M','F+')
    if final_reader:
        from cf_history import install
        install(reader)
    class DiagnosticForecast(Forecast):
        def __init__(self):super().__init__('M','tb2_online'if final_reader else'tb2_forecast');self.unsupported_times=set()
        def evaluate(self,q,dq,state_ns,decision_ns,times,commands,states):
            try:return super().evaluate(q,dq,state_ns,decision_ns,times,commands,states)
            except RuntimeError as e:
                if not any(t in str(e) for t in ('unsupported error bin','speed outside measured error domain')):raise
                self.unsupported_times.add(int(decision_ns))
                table=json.loads((OUT/'TB2/e_M.json').read_text());velocity=np.asarray(commands[-1]);speeds=[float(np.dot(table['lever_m'][l],abs(velocity))) for l in LINKS]
                return dict(raw_lower_m=0.,tube_lower_m=0.,blocker_link_index=-1,blocker_point=[0.,0.,0.],raw_budget_remaining=0,tube_budget_remaining=0,geometric_source_speed_upper_mps=speeds,unsupported_fail_closed=True,reason=str(e),scope='Fail-closed diagnostic; no geometric distance claimed for unsupported bin')
    model=DiagnosticForecast();cf=reader.evaluate(tag,model,0)
    samples=json.loads((destination/'consumed_samples.json').read_text());duration=sum(r['duration_s'] for r in samples)
    unsupported=sum(r['duration_s'] for r in samples if int(r['t_ns']) in model.unsupported_times)
    summary=cf['modes'][0];cf.update(model='TB2-M',lookahead_policy_validation_pending=not final_reader,native_binary_sha256=model.binary_sha256,final_M_reader=final_reader,full_causal_pending21_history=final_reader,unsupported_fail_closed_fraction=unsupported/duration if duration else None,diagnostic_only=True)
    save(destination/'result.json',cf)
    result.update(CF_M_brake_fraction_interval=summary['tube_below_h_fraction_interval'],CF_M_unsupported_fraction=cf['unsupported_fail_closed_fraction'],CF_M_scope='Diagnostic only, conditional on guarded next100Hz frame policy; not a task execution certificate')
    save(folder/'result.json',result);return cf

if __name__=='__main__':
    sys.path.extend([str(ROOT/'.worktrees/online-planner-612/scripts'),str(ROOT/'.worktrees/online-planner-612/experiments/online_handoff_612')])
    with allocation('current window offline CF'):run(sys.argv[1])

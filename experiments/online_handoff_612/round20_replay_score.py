"""Score replay from native receipts without inventing absent SCP publications."""
from pathlib import Path
from round20_protocol import stage
from run_round8_regression import STUDY,load,save,digest

def run(root,folder,entry):
 tag=entry['tag'];out=stage(root);dest=folder/'metrics'/tag;dest.mkdir(parents=True,exist_ok=True)
 clock=load(folder/'timing'/tag/'task_clock.json');hard=load(out/'floor'/tag/(tag+'_summary.json'))
 rt=root/'.runtime_tmp'/tag/'baseline/fixed/runtime';archive=next(rt.glob('*live_'+tag+'.zip'))
 if digest(archive)!=entry['archive_sha256']:raise ValueError('Original archive changed')
 native=load(root/'.runtime_tmp'/tag/'baseline/runs'/(tag+'.json'))['result'];first=native['benchmark_window'].get('first_qualified_pose_ros_ns');lo=clock['arm_clock_ns'];hi=lo+round(clock['target_sim_duration_s']*1e9)
 physical=load(out/'contacts'/tag/'window.json')
 if not physical['whole_window_source_verified']:raise ValueError('Incomplete contact recording')
 result=dict(tag=tag,archive_sha256=entry['archive_sha256'],registered=entry['registered'],clock=clock,
  M0_native_strict_inside_60sim=bool(native.get('strict_success') and first is not None and lo<=first<=hi),
  M0_first_qualified_sim_s=(first-lo)/1e9 if first is not None else None,
  first_confirmed_terminal_rest_sim_ns=entry.get('first_confirmed_terminal_rest_ros_ns'),
  M11_position_m=native['final_position_error_m'],M11_orientation_rad=native['final_orientation_error_rad'],
  S2_measured=hard,S3_native=dict(moving_contact_frames=physical['moving_robot_contact_frames']),
  diagnostic_only=True,timing_release_eligible=False,
  score_scope='Fixed producer bypasses SCP. Original admissions, signed paths, tracker, state and receiver commands are recorded. No SCP publication is synthesized for the generic handoff parser.',
  generic_handoff_score_unavailable='Admission planned transport is not the legacy raw-candidate topic. Parser demands an absent SCP/raw publication; report this limitation rather than inject a fabricated message.')
 save(dest/'metrics.json',result);return result

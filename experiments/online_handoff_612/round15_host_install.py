"""Diagnostic-only idle/30 s variants; the telemetry switch itself is passive."""
from pathlib import Path
from round11_runtime import put,RECORDER


def install(runtime,row):
    if not row.get('host_probe'):return []
    if not row.get('diagnostic') or row.get('probe_sim_s')!=30:raise ValueError('Host probe must be a registered diagnostic 30 sim-s run')
    changed=[];watch=Path('scripts/wait_for_phase_d_goal.py');text=(runtime/watch).read_text();old='    args = ap.parse_args()\n'
    if text.count(old)!=1:raise ValueError('Unknown probe duration hook')
    put(runtime,watch,text.replace(old,old+'    args.timeout_s = 30.0  # Registered host diagnostic, not a task window.\n').encode(),0o755);changed.append(watch)
    if row.get('idle'):
        broker=Path('src/egocentric_arm_planner/scripts/phase_b2_controlled_trial_node.py');text=(runtime/broker).read_text();old='self.goal_pub.publish(self._goal_message())'
        if text.count(old)!=2:raise ValueError('Unknown diagnostic broker goal publications')
        put(runtime,broker,text.replace(old,'None  # Registered idle diagnostic: no EE task goal.').encode(),0o755);changed.append(broker)
    helper=Path('scripts/round15_host_probe.py');put(runtime,helper,Path(__file__).with_name(helper.name).read_bytes(),0o755);changed.append(helper)
    text=(runtime/RECORDER).read_text();anchor='REC_NAMES+=("/phase_e_record_geometry")\n'
    if text.count(anchor)!=1:raise ValueError('Unknown diagnostic observer hook')
    text=text.replace(anchor,anchor+'setsid /usr/bin/python3 -B scripts/round15_host_probe.py > "${LOG}/round15_host_probe.log" 2>&1 &\nREC_PIDS+=("$!")\n')
    put(runtime,RECORDER,text.encode(),0o755);changed.append(RECORDER);return changed

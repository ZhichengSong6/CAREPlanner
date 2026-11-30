"""Source-bound clock inventory for the deployed Round-11 task and its optional branches."""
import argparse
import csv
import hashlib
from pathlib import Path
import re


P="src/egocentric_arm_planner/"
V="src/care_visibility_cdf/scripts/"
M="src/care_confidence_map/"
C="src/care_velocity_controller/"
# Parameterized thresholds are also exported verbatim from the deployment YAML.
# Multiple occurrences retained when the same contract is checked by two paths.
RULES=[
(P+"scripts/candidate_admission.py","receipt_timeout|pipeline_timeout","sim","offer, receiver readiness, retry and absolute candidate expiry"),
(P+"scripts/candidate_admission.py","issued_ros_ns|deadline_ros_ns|issued_ns|lease_deadline","sim","sender-originated immutable ROS lease over offer, delivery and cancellation"),
(P+"scripts/request_invariant.py","deadline|issued_ns|expires|1_000_000_000|100000000","sim","100-ms request invariant and authenticated sender/reviewer lease"),
(P+"scripts/request_invariant_node.py","to_nsec|rospy.Timer|rospy.Duration","sim","physical executor readiness, stamped receipt and request tick"),
(P+"scripts/probe_single_flight_gate_node.py",r'task_now\(\)',"sim","admission sender handshake, cancellation and polling"),
(P+"scripts/optimized_trajectory_continuity_node.py","entry.*deadline|wall_deadline|deadline_ns|_outstanding_sent|_gcdf_outstanding_sent","sim","candidate admission, replacement fence and GCDF/VBC response age"),
(P+"scripts/optimized_trajectory_continuity_node.py","self.(_raw_timeout|.*freshness|.*max_age|.*timeout_s|joint_state_timeout)","sim","candidate, state, tail and receipt freshness"),
(P+"scripts/known_ground.py","wall_budget|thread_time|entered\\+\\.03","host_compute","bound native collision/FK computation including call overhead"),
(P+"scripts/metric_curve_runtime.py","remaining=min|deadline = None","host_compute","occupied geometry CPU budget, task lease rechecked by receiver"),
(P+"scripts/occupied_approach_execution.py","rospy.Duration|age <=|age<=|latest_joint","sim","source age and snapshot staleness, stop sweep, observation refresh"),
(P+"src/local_sparse_scp_planner.cpp","task_deadlines::|min_replan_interval_|current_query_stamp_|state_evidence_retry_deadline_","sim","replan, GCDF response, state retry, replacement budget, goal, ladder and liveness"),
(P+"src/local_sparse_scp_planner.cpp","solver_margin.*age|solver_margin.*stamp|tracking_grid_max_age_s","sim","solver speed feasibility uses the measured full-grid ROS stamp"),
(P+"include/egocentric_arm_planner/prepared_execution_state.hpp","ns>=expires|control_until|receiptFresh|local_until","sim","prepared motion and controller lease"),
(P+"src/velocity_qp_mpc_waypoint.cpp","captured_at|joint_state_timeout_|reference_timeout_|snapshot_timeout_","sim","MPC state, reference and selected snapshot age"),
(P+"src/aligned_view_preview.inc","captured_at","sim","alignment, measured state and prediction identity freshness"),
(P+"src/aligned_view_preview.inc","SteadyTime|WallTime","host_compute","optional preview computation time"),
(P+"src/trajectory_execution_manager.cpp","reference_timeout_|replan_request_min_interval_|smooth_replan_lead|header.stamp.*[<>]|watchdog|Duration\\(.","sim","execution origin, stopping and control freshness"),
(P+"src/trajectory_execution_manager.cpp","proof_budget_s","host_compute","upper CPU budget on refined stopping prediction"),
(P+"scripts/c4_4_verified_regime_manager_node.py","task_now\\(|[(]now -|[(]now-self","sim","regime, task stall, retry ACK and observation progress"),
(P+"scripts/certified_path_runtime.py","task_now\\(|rospy.Timer|handoff_ns|50000000","sim","path, ownership, handoff, 1.5-second review and 50-ms measured state"),
(P+"scripts/certified_path_runtime.py","deadline - time.monotonic|time.monotonic\\(\\) >= deadline|time.monotonic\\(\\) > deadline","host_compute","one-second production certification and bulk RPC budget"),
(P+"scripts/execution_handoff.py","task_now|expire|expires","sim","pending execution ownership and handoff expiry"),
(V+"candidate_replacement_runtime.py","task_now|offered_age|deadline_ns","sim","trigger 1.25 s, owner 4 s, response and retry"),
(V+"replacement_execution_runtime.py","_grant_age|_offered_age|grant_remaining|wait_budget_s","sim","absolute reservation and grant transit, seed wait"),
(V+"replacement_execution_runtime.py","compute_start|generation_budget_s","host_compute","maximum of six physical seconds per inference"),
(V+"vbc_deadline_waypoint_rolling_impl.py","_deadline_abs_s|requires a fresh joint state","sim","R1 waypoint horizon and input freshness"),
(V+"vbc_deadline_waypoint_rolling_impl.py","time.monotonic\\(\\).*deadline|deadline=started","host_compute","paired candidate / corridor compute; original deadline enforced at return"),
(V+"observation_research_trace.py","budget_sim_s|deadline_ros_ns|completion_clock","sim","watcher origin, 60-second task budget and completion ranking"),
(V+"observation_task_rejoin.py","remaining_wall_budget|self.robot_deadline","sim","robot deadline on rank and on return from optional compute"),
(V+"observation_task_rejoin.py","self.started = time.monotonic|self.started \\+ limit_s","host_compute","optional search wall budget; may also end on the task deadline"),
(V+"viewpoint_goal.py","task_now|rospy.Timer","sim","goal validity, timeout, observation-confirmation dwell"),
(V+"viewpoint_goal.py","deadline_monotonic","host_compute","bounded view search"),
(V+"occlusion_reroute_runtime.py","task_now","sim","route publication and stalled view refresh"),
(V+"local_observation_chain.py","task_now|expires","sim","chained local observation lifetime"),
(M+"src/confidence_map_node.cpp","tracking_timer_sim|effectiveLastSeen|tracking_grid_max_age_s|temporal_decay_time_","sim","timestamped ray evidence, grid publication, decay and expiry"),
(M+"src/trajectory_vbc_selector_temporal_cluster_node.cpp","context_clock_timer_sim|refresh_now|predicted_trajectory_timeout_|header.stamp.*now","sim","selector context arrival, predicted refresh and freshness"),
(M+"include/care_confidence_map/tracking_evidence_grid.hpp","tracking_grid_max_age_s","sim","tracking evidence age"),
(C+"include/care_velocity_controller/leased_velocity_core.hpp","timeout_ns|until_ns","sim_controller","controller tick time and stamped execution lease"),
(C+"include/care_velocity_controller/sim_brake_transport.hpp","header.stamp|20000000","sim_controller","command and physical brake receipt identity"),
("scripts/phase_e_window_clock.py","arm_ros_ns|duration_ns","sim","formal exposure interval and success recording"),
("scripts/static_contact_guard.py","fresh_clock=|fresh_contact=|fresh_joint=|heartbeat_monotonic_s","host_supervisor","out-of-band Gazebo pause and journal liveness when clock, physics contact or setup input disappears; this also operates when /clock itself has stopped"),
("experiments/online_handoff_612/directed_episode_watch.py","task_now|start_ros_ns","sim","directed termination and time to capture final receipt"),
]
RULES.append((V+"observation_task_rejoin.py","ros_per_wall|estimated_wall","host_compute","optional multi-head view ranking converts remaining robot time into estimated inference capacity; expiry still uses the stamped robot deadline"))
for name in ("observation_activation_refresh.py","native_view_selection.py","viewpoint_search.py",
             "occupied_occlusion.py","frontier_tof_route.py","rolling_tof_route.py","retained_frontier_route.py"):
    RULES.append((V+name,"monotonic|wall_budget","host_compute","bounded optional geometry/route search or inference profiling"))
RULES.append((P+"scripts/vbc_robustness_prescreen_node.py","end = time.monotonic|while not rospy.is_shutdown","setup","standalone test harness waiting for ROS graph and fixtures, outside the task controller"))


def inventory(root,folder):
    rows=[]
    for name,pattern,kind,purpose in RULES:
        data=(root/name).read_bytes()
        sha=hashlib.sha256(data).hexdigest()
        for idx,line in enumerate(data.decode().splitlines(),1):
            if re.search(pattern,line):
                rows.append([name,idx,kind,purpose,line.strip(),sha])
    def put(name,cols,data):
        with (folder/name).open('w',newline='') as f:
            out=csv.writer(f);out.writerow(cols);out.writerows(data)
    put('clock_decision_sites.csv',['file','line','domain_with_switch','use','statement','sha256'],rows)
    cfg=root/P/'config/planner_c5_5_vbc_gcdf_regime.yaml'
    params=[]
    stack=[]
    for line,s in enumerate(cfg.read_text().splitlines(),1):
        match=re.match(r'^( *)([a-zA-Z_][a-zA-Z0-9_]*):\s*([^#]*?)\s*(?:#.*)?$',s)
        if not match: continue
        indent,name,raw=len(match[1]),match[2],match[3]
        while stack and stack[-1][0]>=indent:stack.pop()
        key='/'.join([v for _,v in stack]+[name])
        if not raw: stack.append((indent,name));continue
        if re.search(r'age|duration|time|interval|_rate|_hz|fresh|dwell|deadline|_period',name):
            params.append([str(cfg.relative_to(root)),line,key,raw])
    put('clock_config.csv',['file','line','parameter','configured_value'],params)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    inventory(Path(__file__).resolve().parents[2],args.output)

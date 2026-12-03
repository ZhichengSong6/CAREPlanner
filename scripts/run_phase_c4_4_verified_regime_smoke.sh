#!/usr/bin/env bash
set -u -o pipefail
SUMMARY_STATE_CLOCK_COHERENT="${SUMMARY_STATE_CLOCK_COHERENT:-false}"
FIXED_START_RECOVERY_ENABLED="${FIXED_START_RECOVERY_ENABLED:-false}"
FIXED_START_REBASE_REAUDIT_ENABLED="${FIXED_START_REBASE_REAUDIT_ENABLED:-false}"

REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
CASE_FILE="${CASE_FILE:-${REPO}/src/egocentric_arm_planner/config/phase_c2_vbc_cases.json}"
CONFIG_FILE="${CONFIG_FILE:-${REPO}/src/egocentric_arm_planner/config/planner_phase1_c4_3_planner.yaml}"
CASE_ID="${CASE_ID:-case_003}"
RUN_SECONDS="${RUN_SECONDS:-8.0}"
# Visualization controls. Keep formal benchmarks headless by default; set these
# to true for an otherwise identical Gazebo + RViz execution.
GAZEBO_GUI="${GAZEBO_GUI:-false}"
USE_RVIZ="${USE_RVIZ:-false}"
WORLD_FILE="${WORLD_FILE:-${REPO}/src/arm_description/worlds/maixsense_empty.world}"
CONFIDENCE_MAP_CONFIG_FILE="${CONFIDENCE_MAP_CONFIG_FILE:-${REPO}/src/care_confidence_map/config/confidence_map.yaml}"
TOF_FUSION_CONFIG_FILE="${TOF_FUSION_CONFIG_FILE:-${REPO}/src/care_confidence_map/config/tof_fusion_self_filter.yaml}"
TOF_FUSION_ENABLED="${TOF_FUSION_ENABLED:-false}"
REQUIRE_REAL_TOF_READINESS="${REQUIRE_REAL_TOF_READINESS:-false}"
PERCEPTION_READY_TIMEOUT_S="${PERCEPTION_READY_TIMEOUT_S:-20}"
if [ "${REQUIRE_REAL_TOF_READINESS}" = "true" ] && [ -z "${DISPLAY:-}" ]; then
  echo "[ERROR] Missing DISPLAY: Gazebo depth cameras need rendering even with gazebo_gui=false" >&2
  exit 2
fi
RUNTIME_SELF_HIT_RVIZ_DIAG_ENABLED="${RUNTIME_SELF_HIT_RVIZ_DIAG_ENABLED:-false}"
TRAJECTORY_RISK_REFRESH_BODY_PRIOR_BEFORE_QUERY="${TRAJECTORY_RISK_REFRESH_BODY_PRIOR_BEFORE_QUERY:-false}"
EXECUTION_GCDF_AUDIT_ENABLED="${EXECUTION_GCDF_AUDIT_ENABLED:-false}"
EXECUTION_GCDF_WARNING_MARGIN="${EXECUTION_GCDF_WARNING_MARGIN:-0.05}"
EXECUTION_GCDF_HARD_MARGIN="${EXECUTION_GCDF_HARD_MARGIN:-0.0}"
EXECUTION_GCDF_STALE_TIMEOUT_S="${EXECUTION_GCDF_STALE_TIMEOUT_S:-0.35}"
GCDF_BODY_INFLATION_M="${GCDF_BODY_INFLATION_M:-0.0}"
GEOMETRY_BACKEND="${GEOMETRY_BACKEND:-primitive}"
CONFIDENCE_QUERY_DEDICATED_QUEUE="${CONFIDENCE_QUERY_DEDICATED_QUEUE:-true}"
# Legacy override, used only if at least one geometry consumer selects samples.
BODY_SAMPLES_FILE="${BODY_SAMPLES_FILE:-}"
case "${GEOMETRY_BACKEND}" in
  samples|primitive) ;;
  *) echo "Invalid GEOMETRY_BACKEND: ${GEOMETRY_BACKEND}" >&2; exit 2 ;;
esac
GCDF_GEOMETRY_BACKEND="${GCDF_GEOMETRY_BACKEND:-${GEOMETRY_BACKEND}}"
BODY_PRIOR_GEOMETRY_BACKEND="${BODY_PRIOR_GEOMETRY_BACKEND:-${GEOMETRY_BACKEND}}"
DIAGNOSTIC_GEOMETRY_BACKEND="${DIAGNOSTIC_GEOMETRY_BACKEND:-${GEOMETRY_BACKEND}}"
case "${DIAGNOSTIC_GEOMETRY_BACKEND}" in
  samples|primitive) ;;
  *) echo "Invalid DIAGNOSTIC_GEOMETRY_BACKEND: ${DIAGNOSTIC_GEOMETRY_BACKEND}" >&2; exit 2 ;;
esac
case "${BODY_PRIOR_GEOMETRY_BACKEND}" in
  samples|primitive) ;;
  *) echo "Invalid BODY_PRIOR_GEOMETRY_BACKEND: ${BODY_PRIOR_GEOMETRY_BACKEND}" >&2; exit 2 ;;
esac
case "${GCDF_GEOMETRY_BACKEND}" in
  samples|primitive) ;;
  *) echo "Invalid GCDF_GEOMETRY_BACKEND: ${GCDF_GEOMETRY_BACKEND}" >&2; exit 2 ;;
esac
GCDF_EXPORT_NODE=trajectory_risk_node
if [[ "${GCDF_GEOMETRY_BACKEND}" == "primitive" ]]; then
  GCDF_EXPORT_NODE=gcdf_primitive_anchors
fi
INITIAL_GATE_MAX_TRIES="${INITIAL_GATE_MAX_TRIES:-400}"
INITIAL_GATE_ECHO_TIMEOUT="${INITIAL_GATE_ECHO_TIMEOUT:-1.0}"
NCDF_ENV="${NCDF_ENV:-ncdf_l4c}"
VISIBILITY_ENV="${VISIBILITY_ENV:-ncdf_l4c}"
NCDF_DEVICE="${NCDF_DEVICE:-cpu}"
CARE_WEIGHT="${CARE_WEIGHT:-3000.0}"
SAFETY_MARGIN="${SAFETY_MARGIN:-0.30}"
PREDICTION_TIMEOUT="${PREDICTION_TIMEOUT:-0.20}"
CANDIDATE_UNSAFE_REQUIRED="${CANDIDATE_UNSAFE_REQUIRED:-2}"
EXECUTION_UNSAFE_REQUIRED="${EXECUTION_UNSAFE_REQUIRED:-2}"
PROBE_SAFE_COMMITS="${PROBE_SAFE_COMMITS:-3}"
# Preserve C4.4 behavior by default. C4.5/C4.6 wrappers override this explicitly.
REGION_SCHEDULE_MODE="${REGION_SCHEDULE_MODE:-shared_persistent}"
TRAJECTORY_RISK_INPUT_TOPIC="${TRAJECTORY_RISK_INPUT_TOPIC:-/care_planner/task_trajectory}"
FORBIDDEN_SPACE_PAIR_PUBLISH_ENABLED="${FORBIDDEN_SPACE_PAIR_PUBLISH_ENABLED:-false}"
FORBIDDEN_SPACE_PAIR_TOPIC="${FORBIDDEN_SPACE_PAIR_TOPIC:-/care_planner/trajectory_risk/body_sweep_anchors}"
FORBIDDEN_SPACE_CONFIDENCE_THRESHOLD="${FORBIDDEN_SPACE_CONFIDENCE_THRESHOLD:-0.50}"
CDF_SHADOW_ENABLED="${CDF_SHADOW_ENABLED:-false}"
CDF_SHADOW_SAFETY_MARGIN="${CDF_SHADOW_SAFETY_MARGIN:-0.0}"
CDF_SHADOW_TRUST_REGION_Q_INF="${CDF_SHADOW_TRUST_REGION_Q_INF:-0.20}"
CDF_SHADOW_HORIZON_STEPS="${CDF_SHADOW_HORIZON_STEPS:-20}"
CDF_SHADOW_SNAPSHOT_TIMEOUT="${CDF_SHADOW_SNAPSHOT_TIMEOUT:-0.75}"
CDF_SHADOW_CONSTRAINT_BATCH_TOPIC="${CDF_SHADOW_CONSTRAINT_BATCH_TOPIC:-/care_planner/collision_cdf/constraint_batch}"
CDF_SHADOW_PREDICTION_TOPIC="${CDF_SHADOW_PREDICTION_TOPIC:-/care_planner/mpc/cdf_shadow_predicted_trajectory}"
CDF_SHADOW_SUMMARY_TOPIC="${CDF_SHADOW_SUMMARY_TOPIC:-/care_planner/mpc/cdf_shadow_summary}"
CDF_SELECTOR_ENABLED="${CDF_SELECTOR_ENABLED:-false}"
CDF_SELECTOR_GPU_SOCKET="${CDF_SELECTOR_GPU_SOCKET:-/tmp/care_collision_cdf_gpu.sock}"
CDF_SELECTOR_OUTPUT_JSONL="${CDF_SELECTOR_OUTPUT_JSONL:-/tmp/c5_3a_cpp_selector_gpu.jsonl}"
CDF_SELECTOR_RATE="${CDF_SELECTOR_RATE:-20.0}"
CDF_SELECTOR_MAP_RESOLUTION="${CDF_SELECTOR_MAP_RESOLUTION:-0.05}"
CDF_SELECTOR_PROXIMITY_MARGIN="${CDF_SELECTOR_PROXIMITY_MARGIN:-0.075}"
CDF_SELECTOR_MAX_PAIRS_PER_STEP="${CDF_SELECTOR_MAX_PAIRS_PER_STEP:-250}"
CDF_SELECTOR_SIGNED_ZERO_BAND="${CDF_SELECTOR_SIGNED_ZERO_BAND:-0.05}"
CDF_SHADOW_VBC_AUDIT_ENABLED="${CDF_SHADOW_VBC_AUDIT_ENABLED:-false}"
CDF_SHADOW_VBC_EVENT_DRIVEN_EVAL="${CDF_SHADOW_VBC_EVENT_DRIVEN_EVAL:-true}"
CDF_SHADOW_VBC_SUMMARY_TOPIC="${CDF_SHADOW_VBC_SUMMARY_TOPIC:-/care_planner/cdf_shadow_vbc/summary}"

# C5.4 event-triggered local trajectory optimizer. Default false preserves
# frozen C4.x behavior.
USE_LOCAL_SPARSE_SCP="${USE_LOCAL_SPARSE_SCP:-false}"
LOCAL_SCP_GPU_SOCKET="${LOCAL_SCP_GPU_SOCKET:-/tmp/care_collision_cdf_gpu_c5_4.sock}"
LOCAL_SCP_SELECTOR_JSONL="${LOCAL_SCP_SELECTOR_JSONL:-/tmp/c5_4_local_scp_selector.jsonl}"
LOCAL_SCP_PROXIMITY_MARGIN="${LOCAL_SCP_PROXIMITY_MARGIN:-0.025}"
FINAL_GCDF_SAFETY_MARGIN="${FINAL_GCDF_SAFETY_MARGIN:-0.0}"
VBC_GEOMETRY_BACKEND="${VBC_GEOMETRY_BACKEND:-${GEOMETRY_BACKEND}}"
# Primitive tests use an explicit 10 mm visibility envelope. Keep the legacy
# sample baseline and caller overrides available for controlled comparisons.
if [[ "${VBC_GEOMETRY_BACKEND}" == "primitive" ]]; then
  VBC_SWEPT_VOLUME_MARGIN_M="${VBC_SWEPT_VOLUME_MARGIN_M:-0.010}"
  PRIMITIVE_TRACKING_GUARD=true
else
  VBC_SWEPT_VOLUME_MARGIN_M="${VBC_SWEPT_VOLUME_MARGIN_M:-0.0}"
  PRIMITIVE_TRACKING_GUARD=false
fi
EXECUTION_VBC_SWEPT_VOLUME_MARGIN_M="${EXECUTION_VBC_SWEPT_VOLUME_MARGIN_M:-${VBC_SWEPT_VOLUME_MARGIN_M}}"
VBC_CONTINUOUS_MOTION_BOUND_ENABLED="${VBC_CONTINUOUS_MOTION_BOUND_ENABLED:-true}"
# Keep the runtime tracker threshold independent from the VBC swept-volume
# margin. The tracker defaults to the requested 20 mm tolerance; callers can
# override it for a controlled comparison without changing VBC certification.
TRACKER_CERTIFIED_MARGIN_M="${TRACKER_CERTIFIED_MARGIN_M:-0.020}"
BODY_SAMPLES_LAUNCH_ARGS=()
if [[ "${GCDF_GEOMETRY_BACKEND}" == samples || "${BODY_PRIOR_GEOMETRY_BACKEND}" == samples ||
      "${DIAGNOSTIC_GEOMETRY_BACKEND}" == samples || "${VBC_GEOMETRY_BACKEND}" == samples ]]; then
  BODY_SAMPLES_FILE="${BODY_SAMPLES_FILE:-${REPO}/src/care_confidence_map/config/body_samples.yaml}"
  BODY_SAMPLES_LAUNCH_ARGS=("body_samples_file:=${BODY_SAMPLES_FILE}")
fi
LOCAL_SCP_CANDIDATE_TOPIC="${LOCAL_SCP_CANDIDATE_TOPIC:-/care_planner/local_planner/candidate_trajectory}"
LOCAL_SCP_SUMMARY_TOPIC="${LOCAL_SCP_SUMMARY_TOPIC:-/care_planner/local_planner/summary}"
LOCAL_SCP_REPLAN_TOPIC="${LOCAL_SCP_REPLAN_TOPIC:-/care_planner/local_planner/replan_request}"

# C5.8/C5.9 commit-pipeline capabilities. Defaults preserve legacy C4.x.
FINAL_EXECUTABLE_GCDF_ENABLED="${FINAL_EXECUTABLE_GCDF_ENABLED:-false}"
COMMITTED_CONTINUATION_ENABLED="${COMMITTED_CONTINUATION_ENABLED:-true}"
EXECUTION_AUDIT_STREAM_ENABLED="${EXECUTION_AUDIT_STREAM_ENABLED:-false}"
EXECUTION_VBC_TRAJECTORY_TOPIC="${EXECUTION_VBC_TRAJECTORY_TOPIC:-/care_planner/committed_trajectory}"
EXECUTION_VBC_EVENT_DRIVEN_EVAL="${EXECUTION_VBC_EVENT_DRIVEN_EVAL:-true}"
VERIFICATION_TCP_NODELAY="${VERIFICATION_TCP_NODELAY:-true}"
VBC_CONFIDENCE_QUERY_PERSISTENT="${VBC_CONFIDENCE_QUERY_PERSISTENT:-true}"
PROBE_SINGLE_FLIGHT_ENABLED="${PROBE_SINGLE_FLIGHT_ENABLED:-false}"
PROBE_SINGLE_FLIGHT_TOPIC="${PROBE_SINGLE_FLIGHT_TOPIC:-/care_planner/local_planner/candidate_trajectory_single_flight}"
PROBE_SINGLE_FLIGHT_SUMMARY_TOPIC="${PROBE_SINGLE_FLIGHT_SUMMARY_TOPIC:-/care_planner/execution/probe_single_flight_summary}"

# C4.8 compatibility. C4.9 exports the historical C4_REPAIR_* variables;
# C5.4 leaves this disabled and verifies the complete optimized trajectory.
REPAIR_PREFIX_VERIFY="${REPAIR_PREFIX_VERIFY:-${C4_REPAIR_PREFIX_VERIFY:-0}}"
REPAIR_PREFIX_S="${REPAIR_PREFIX_S:-${C4_REPAIR_PREFIX_S:-0.15}}"
PROBE_PREFIX_S="${PROBE_PREFIX_S:-0.15}"
SMOOTH_HANDOFF_ENABLED="${SMOOTH_HANDOFF_ENABLED:-false}"
REPAIR_BRAKE_DT_S="${REPAIR_BRAKE_DT_S:-${C4_REPAIR_BRAKE_DT_S:-0.05}}"
REPAIR_HOLD_S="${REPAIR_HOLD_S:-${C4_REPAIR_HOLD_S:-0.10}}"
CYCLE_RECOVERY_ENABLED="${CYCLE_RECOVERY_ENABLED:-false}"
ADAPTIVE_REFINEMENT_ENABLED="${ADAPTIVE_REFINEMENT_ENABLED:-false}"
FRONTIER_STEERING_ENABLED="${FRONTIER_STEERING_ENABLED:-true}"
VBC_GATED_FRONTIER_STEP_ENABLED="${VBC_GATED_FRONTIER_STEP_ENABLED:-false}"
FRONTIER_STEP_INF="${FRONTIER_STEP_INF:-0.05}"
FRONTIER_VBC_ESCALATION_ENABLED="${FRONTIER_VBC_ESCALATION_ENABLED:-false}"
FRONTIER_VBC_ESCALATION_AFTER="${FRONTIER_VBC_ESCALATION_AFTER:-3}"
FRONTIER_ESCALATED_STEP_INF="${FRONTIER_ESCALATED_STEP_INF:-0.10}"
ENABLE_ORACLE_DIAGNOSTICS="${ENABLE_ORACLE_DIAGNOSTICS:-false}"

# Optional scalar + 8-head hybrid visibility steering.  Disabled by default so
# historical C4/C5 runs are unchanged.  Phase-E per-sensor experiments opt in.
PER_SENSOR_HYBRID_ENABLED="${PER_SENSOR_HYBRID_ENABLED:-false}"
FINAL_VBC_RECOVERY_ENABLED="${FINAL_VBC_RECOVERY_ENABLED:-false}"
PER_SENSOR_CHECKPOINT="${PER_SENSOR_CHECKPOINT:-${REPO}/src/care_visibility_cdf/checkpoints/hierarchical9_r1_scratch50k/final.pt}"
PER_SENSOR_SELF_FILTER_URDF="${PER_SENSOR_SELF_FILTER_URDF:-${REPO}/src/arm_description/urdf/Arm_with_self_filter_collision.urdf}"
PER_SENSOR_BRANCH_ASCENT_STEPS="${PER_SENSOR_BRANCH_ASCENT_STEPS:-1}"
PER_SENSOR_BRANCH_STEP_SIZE="${PER_SENSOR_BRANCH_STEP_SIZE:-0.05}"
PER_SENSOR_BRANCH_MAX_STEP_NORM="${PER_SENSOR_BRANCH_MAX_STEP_NORM:-0.25}"
PER_SENSOR_MAX_BRANCH_ATTEMPTS="${PER_SENSOR_MAX_BRANCH_ATTEMPTS:-4}"
PER_SENSOR_MIN_CONSERVATIVE_G="${PER_SENSOR_MIN_CONSERVATIVE_G:-0.0}"
PER_SENSOR_REQUIRE_PRIMITIVE_LOS="${PER_SENSOR_REQUIRE_PRIMITIVE_LOS:-true}"
PER_SENSOR_ALLOW_NOMINAL_PROPOSALS="${PER_SENSOR_ALLOW_NOMINAL_PROPOSALS:-false}"
PER_SENSOR_HIGH_WITNESS_PRIORITY_ENABLED="${PER_SENSOR_HIGH_WITNESS_PRIORITY_ENABLED:-false}"
PER_SENSOR_HIGH_WITNESS_Z_MIN="${PER_SENSOR_HIGH_WITNESS_Z_MIN:-0.85}"

# Optional online task-success stop. Defaults off here so historical C4/C5
# diagnostics retain their fixed-duration semantics. Phase-D enables it.
EARLY_STOP_ON_GOAL="${EARLY_STOP_ON_GOAL:-false}"
if [ "${REQUIRE_REAL_TOF_READINESS}" = "true" ] && \
   [ "${EARLY_STOP_ON_GOAL}" != "true" ] && [ "${EARLY_STOP_ON_GOAL}" != "1" ]; then
  echo "[ERROR] Real-ToF qualification requires the pre-goal benchmark arm protocol" >&2
  exit 2
fi
GOAL_POSITION_TOLERANCE_M="${GOAL_POSITION_TOLERANCE_M:-0.02}"
GOAL_ORIENTATION_TOLERANCE_RAD="${GOAL_ORIENTATION_TOLERANCE_RAD:-0.20}"
GOAL_SUCCESS_HOLD_S="${GOAL_SUCCESS_HOLD_S:-0.10}"
GOAL_SETTLE_VELOCITY_INF_RAD_S="${GOAL_SETTLE_VELOCITY_INF_RAD_S:-0.05}"
GOAL_SETTLE_TIMEOUT_S="${GOAL_SETTLE_TIMEOUT_S:-1.0}"
GOAL_POST_SUCCESS_RECORD_S="${GOAL_POST_SUCCESS_RECORD_S:-0.0}"
GOAL_OBSERVE_TERMINAL_STOP="${GOAL_OBSERVE_TERMINAL_STOP:-false}"

# Recording profile:
#   full             = historical diagnostics used by formal C4/C5 runs.
#   self_filter_perf = lean Phase-E perception/safety recording for frequency
#                      tests; avoids dozens of rostopic echo processes
#                      perturbing Gazebo wall-clock real-time factor.
RECORDING_PROFILE="${RECORDING_PROFILE:-full}"
# Optional exact GCDF pair audit. When enabled, retain the complete local and
# final CDF batches (point coordinates, timestep, source, distance and
# linearization) so a VBC witness can be matched against the actual GCDF
# input. Keep this opt-in because the messages contain dense arrays.
LOCAL_CDF_PAIR_AUDIT_ENABLED="${LOCAL_CDF_PAIR_AUDIT_ENABLED:-false}"

OUT="${OUT:-${REPO}/outputs/phase_c4_4_verified_regime_smoke/${CASE_ID}}"
LOG="${LOG:-${REPO}/logs/phase_c4_4_verified_regime_smoke/${CASE_ID}}"

if [ "${USE_LOCAL_SPARSE_SCP}" = "true" ]; then
  RAW_PLANNER_TOPIC="${LOCAL_SCP_CANDIDATE_TOPIC}"
  TRAJECTORY_RISK_INPUT_TOPIC="${LOCAL_SCP_CANDIDATE_TOPIC}"
else
  RAW_PLANNER_TOPIC="/care_planner/mpc/predicted_trajectory"
fi
RAW_MPC_TOPIC="${RAW_PLANNER_TOPIC}"
if [ "${PROBE_SINGLE_FLIGHT_ENABLED}" = "true" ]; then
  COMMIT_PIPELINE_CANDIDATE_TOPIC="${PROBE_SINGLE_FLIGHT_TOPIC}"
else
  COMMIT_PIPELINE_CANDIDATE_TOPIC="${RAW_PLANNER_TOPIC}"
fi

if [ "${PROBE_SINGLE_FLIGHT_ENABLED}" = "true" ] && \
   [ "${COMMIT_PIPELINE_CANDIDATE_TOPIC}" = "${RAW_PLANNER_TOPIC}" ]; then
  echo "[ERROR] PROBE single-flight enabled but commit pipeline still bypasses gate" >&2
  exit 2
fi

VERIFY_TOPIC="/care_planner/optimized_trajectory"
COMMITTED_TOPIC="/care_planner/committed_trajectory"
CANDIDATE_VBC_TOPIC="/care_planner/candidate_vbc/summary"
EXECUTION_VBC_TOPIC="/care_planner/execution_vbc/summary"
EXECUTION_VBC_ACTIVE_SET_BUNDLE_TOPIC="/care_planner/execution_vbc/audit_active_set_bundle"
REGIME_TOPIC="/care_planner/c4_4/regime_summary"
TRACKER_DESIRED_TOPIC="/care_planner/execution/tracker_velocity_desired"
ACTUATOR_TOPIC="/care_arm/arm_group_velocity_controller/command"
ACTUATOR_COMMAND_WATCHDOG="${ACTUATOR_COMMAND_WATCHDOG:-false}"
STOP_SHADOW_ENABLED="${STOP_SHADOW_ENABLED:-false}"
STOP_SHADOW_RATE="${STOP_SHADOW_RATE:-5}"
STOP_SHADOW_PYTHON="${STOP_SHADOW_PYTHON:-python3}"
case "${STOP_SHADOW_ENABLED}" in
  true)
    if [[ "${ACTUATOR_COMMAND_WATCHDOG}" != "true" || ! -x "${STOP_SHADOW_PYTHON}" ]]; then
      echo "[ERROR] stop shadow requires the stamped watchdog and its Python environment" >&2
      exit 2
    fi
    ;;
  false) ;;
  *) echo "STOP_SHADOW_ENABLED must be true or false" >&2; exit 2 ;;
esac
LIMITER_OUTPUT_TOPIC="${ACTUATOR_TOPIC}"
LIMITER_STAMPED_TOPIC=""
case "${ACTUATOR_COMMAND_WATCHDOG}" in
  true)
    LIMITER_OUTPUT_TOPIC="/care_arm/arm_group_velocity_controller/requested_command"
    LIMITER_STAMPED_TOPIC="/care_arm/arm_group_velocity_controller/command_stamped"
    ;;
  false) ;;
  *) echo "ACTUATOR_COMMAND_WATCHDOG must be true or false" >&2; exit 2 ;;
esac
SCHEDULE_TOPIC="/care_planner/active_sensing/visibility_waypoint_schedule"
SCHEDULE_SUMMARY_TOPIC="/care_planner/active_sensing/visibility_waypoint_schedule_summary"

cd "${REPO}" || exit 1
source devel/setup.bash

python3 -m py_compile \
  src/care_visibility_cdf/scripts/per_sensor_visibility_runtime.py \
  src/care_visibility_cdf/scripts/vbc_deadline_waypoint_rolling_impl.py \
  src/care_visibility_cdf/scripts/vbc_deadline_waypoint_online_node.py

if [[ "${PER_SENSOR_HYBRID_ENABLED}" == "true" || "${PER_SENSOR_HYBRID_ENABLED}" == "1" ]]; then
  if [[ ! -f "${PER_SENSOR_CHECKPOINT}" ]]; then
    echo "[ERROR] per-sensor hybrid checkpoint not found: ${PER_SENSOR_CHECKPOINT}" >&2
    exit 2
  fi
  if [[ ! -f "${PER_SENSOR_SELF_FILTER_URDF}" ]]; then
    echo "[ERROR] per-sensor self-filter URDF not found: ${PER_SENSOR_SELF_FILTER_URDF}" >&2
    exit 2
  fi
fi

# Never overwrite another trial or user log. Callers must allocate fresh paths.
if [[ -e "${OUT}" || -e "${LOG}" ]]; then
  echo "[ERROR] OUT/LOG already exists; choose fresh trial directories." >&2
  exit 2
fi
mkdir -p "$(dirname -- "${OUT}")" "$(dirname -- "${LOG}")" || exit 2
mkdir -- "${OUT}" "${LOG}" || exit 2
mkdir -- "${OUT}/projector_traces" || exit 2

if timeout 2 rosnode list >/dev/null 2>&1; then
  echo "[ERROR] ROS master already running. Close other ROS/Gazebo sessions first."
  exit 1
fi

if [[ -n "${CONDA_SH:-}" && -f "${CONDA_SH}" ]]; then
  :
elif [[ -n "${CONDA_SH:-}" && -f "${CONDA_SH}" ]]; then
  :
elif [ -f "${HOME}/anaconda3/etc/profile.d/conda.sh" ]; then
  CONDA_SH="${HOME}/anaconda3/etc/profile.d/conda.sh"
elif [ -f "${HOME}/miniconda3/etc/profile.d/conda.sh" ]; then
  CONDA_SH="${HOME}/miniconda3/etc/profile.d/conda.sh"
else
  echo "[ERROR] conda.sh not found"
  exit 1
fi

if ! CASE_LINE="$(python3 - "${CASE_FILE}" "${CASE_ID}" <<'PY'
import json,sys
p,cid=sys.argv[1:]
d=json.load(open(p)); c=next((x for x in d['cases'] if x['case_id']==cid),None)
if c is None:
    raise SystemExit('unknown case_id: '+cid)
q0=c.get('initial_q',[0.0]*7)
if len(q0)!=7:
    raise SystemExit('initial_q must have 7 values for '+cid)
print(*c['goal_position'],*c['goal_orientation'],*q0)
PY
)"; then
  echo "[ERROR] failed to resolve controlled-trial CASE_ID=${CASE_ID}" >&2
  exit 2
fi
read -r GX GY GZ GQX GQY GQZ GQW \
  IQ1 IQ2 IQ3 IQ4 IQ5 IQ6 IQ7 <<< "${CASE_LINE}"
if [[ -z "${GX:-}" || -z "${GY:-}" || -z "${GZ:-}" || -z "${GQW:-}" || -z "${IQ7:-}" ]]; then
  echo "[ERROR] incomplete case resolved for CASE_ID=${CASE_ID}: ${CASE_LINE}" >&2
  exit 2
fi
INITIAL_Q_TOL_RAD="${INITIAL_Q_TOL_RAD:-0.03}"
FORCE_ZERO_INITIAL_Q="${FORCE_ZERO_INITIAL_Q:-false}"
if [[ "${FORCE_ZERO_INITIAL_Q}" == "true" || "${FORCE_ZERO_INITIAL_Q}" == "1" ]]; then
  IQ1="0.0"; IQ2="0.0"; IQ3="0.0"; IQ4="0.0"; IQ5="0.0"; IQ6="0.0"; IQ7="0.0"
  echo "[INITIAL Q] qualification override: exact zero/home configuration"
else
  # Gazebo spawn_model's argparse may misparse negative scientific notation
  # (e.g. -8e-07) as an option token after -J. Canonicalize all joint values
  # to fixed-point decimal strings before passing them through roslaunch.
  read -r IQ1 IQ2 IQ3 IQ4 IQ5 IQ6 IQ7 <<< "$(python3 - "${IQ1}" "${IQ2}" "${IQ3}" "${IQ4}" "${IQ5}" "${IQ6}" "${IQ7}" <<'PY'
import sys
print(*(f"{float(x):.12f}" for x in sys.argv[1:8]))
PY
)"
fi
echo "[INITIAL Q] [${IQ1}, ${IQ2}, ${IQ3}, ${IQ4}, ${IQ5}, ${IQ6}, ${IQ7}]"

# Gazebo Classic's spawn_model -J path calls SetModelConfiguration after spawn.
# Controlled A/B testing showed that this path can nondeterministically leave
# Gazebo child-link / preserved ToF render poses offset from ROS TF by exactly
# the joint-origin translations (link2 ~=37.7 mm, link4/render ~=45 mm).
#
# For the exact zero/home configuration there is no reason to invoke -J at all:
# let the URDF spawn naturally at q=0.  Keep an explicit env override for
# diagnostics / legacy nonzero-q experiments.
APPLY_INITIAL_JOINT_OVERRIDES="${APPLY_INITIAL_JOINT_OVERRIDES:-auto}"
if [[ "${APPLY_INITIAL_JOINT_OVERRIDES}" == "auto" ]]; then
  if python3 - "${IQ1}" "${IQ2}" "${IQ3}" "${IQ4}" "${IQ5}" "${IQ6}" "${IQ7}" <<'PY'
import sys
q=[float(x) for x in sys.argv[1:]]
raise SystemExit(0 if max(abs(x) for x in q) <= 1e-10 else 1)
PY
  then
    APPLY_INITIAL_JOINT_OVERRIDES="false"
  else
    APPLY_INITIAL_JOINT_OVERRIDES="true"
  fi
fi
echo "[INITIAL Q] apply_initial_joint_overrides=${APPLY_INITIAL_JOINT_OVERRIDES}"

GAZEBO_PID=""; GEN_PID=""; CONTROL_PID=""; TRACKER_PID=""; SHADOW_PID=""; SCENE_GUARD_PID=""
REC_PIDS=()
REC_NAMES=()
# A unique token prevents a stale/latching arm message from another run from
# dispatching this benchmark goal. The broker's existing prior gates stay on.
export CARE_BENCHMARK_ARM_TOKEN=""
if [ "${EARLY_STOP_ON_GOAL}" = "true" ] || [ "${EARLY_STOP_ON_GOAL}" = "1" ]; then
  TERMINAL_OBSERVATION_ARGS=()
  if [ "${GOAL_OBSERVE_TERMINAL_STOP}" = "true" ]; then
    TERMINAL_OBSERVATION_ARGS+=(--observe-terminal-stop)
  fi
  export CARE_BENCHMARK_ARM_TOKEN="$(python3 -c 'import uuid; print(uuid.uuid4().hex)')"
fi
kill_group() {
  local pid="${1:-}"; [ -z "${pid}" ] && return 0
  local attempt
  if kill -0 "${pid}" 2>/dev/null; then
    kill -INT -- "-${pid}" 2>/dev/null || true
    for attempt in {1..50}; do kill -0 "${pid}" 2>/dev/null || break; sleep 0.1; done
  fi
  if kill -0 "${pid}" 2>/dev/null; then
    kill -TERM -- "-${pid}" 2>/dev/null || true
    for attempt in {1..20}; do kill -0 "${pid}" 2>/dev/null || break; sleep 0.1; done
  fi
  if kill -0 "${pid}" 2>/dev/null; then kill -KILL -- "-${pid}" 2>/dev/null || true; fi
  wait "${pid}" 2>/dev/null || true
}
cleanup() {
  kill_group "${SHADOW_PID}"; SHADOW_PID=""
  for pid in "${REC_PIDS[@]:-}"; do kill_group "${pid}"; done
  REC_PIDS=()
  kill_group "${CONTROL_PID}"; CONTROL_PID=""
  kill_group "${GEN_PID}"; GEN_PID=""
  kill_group "${TRACKER_PID}"; TRACKER_PID=""
  kill_group "${SCENE_GUARD_PID}"; SCENE_GUARD_PID=""
  kill_group "${GAZEBO_PID}"; GAZEBO_PID=""
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

echo "[VIS] gazebo_gui=${GAZEBO_GUI} use_rviz=${USE_RVIZ} world_file=${WORLD_FILE}"
setsid roslaunch arm_description gazebo_velocity_control.launch \
  use_command_watchdog:="${ACTUATOR_COMMAND_WATCHDOG}" \
  world_file:="${WORLD_FILE}" \
  gazebo_gui:="${GAZEBO_GUI}" use_rviz:="${USE_RVIZ}" \
  apply_initial_joint_overrides:="${APPLY_INITIAL_JOINT_OVERRIDES}" \
  initial_joint1:="${IQ1}" \
  initial_joint2:="${IQ2}" \
  initial_joint3:="${IQ3}" \
  initial_joint4:="${IQ4}" \
  initial_wrist_joint1:="${IQ5}" \
  initial_wrist_joint2:="${IQ6}" \
  initial_wrist_joint3:="${IQ7}" \
  > "${LOG}/gazebo.log" 2>&1 &
GAZEBO_PID=$!

if [ -n "${CARE_SCENE_GUARD_PREFIX:-}" ]; then
  setsid python3 -B scripts/static_contact_guard.py > "${LOG}/static_contact_guard.log" 2>&1 &
  SCENE_GUARD_PID=$!
  REC_NAMES+=("/phase_e_static_contact_guard")
fi

echo "[WAIT] Gazebo robot/controller readiness: waiting for one /care_arm/joint_states message"
if ! python3 - <<'PY'
import sys
import rospy
from sensor_msgs.msg import JointState

topic = "/care_arm/joint_states"
rospy.init_node(
    "careplanner_gazebo_joint_state_ready",
    anonymous=True,
    disable_signals=True,
)
try:
    msg = rospy.wait_for_message(topic, JointState, timeout=20.0)
except rospy.ROSException as exc:
    print(f"[ERROR] timed out waiting for {topic}: {exc}", file=sys.stderr)
    raise SystemExit(1)

print(
    "[READY] Gazebo robot spawned and joint state is live: "
    f"names={len(msg.name)} positions={len(msg.position)}"
)
PY
then
  echo "[ERROR] Gazebo robot/controller readiness failed"
  echo "[DEBUG] joint-state-like topics:"
  rostopic list 2>/dev/null | grep -E 'joint|state' || true
  echo "[DEBUG] expected topic info:"
  rostopic info /care_arm/joint_states 2>/dev/null || true
  echo "[DEBUG] controller states:"
  rosservice call /care_arm/controller_manager/list_controllers 2>/dev/null || true
  echo "[DEBUG] ROS nodes:"
  rosnode list 2>/dev/null || true
  echo "[DEBUG] gazebo log: ${LOG}/gazebo.log"
  tail -n 260 "${LOG}/gazebo.log" 2>/dev/null || true
  exit 1
fi

if [[ "${ACTUATOR_COMMAND_WATCHDOG}" == "true" ]]; then
  if ! python3 - <<'PY'
import rospy
from controller_manager_msgs.srv import ListControllers
rospy.init_node('careplanner_watchdog_controller_ready', anonymous=True, disable_signals=True)
service='/care_arm/controller_manager/list_controllers'
rospy.wait_for_service(service, timeout=10.)
controllers=rospy.ServiceProxy(service,ListControllers)().controller
matches=[c for c in controllers if c.name=='arm_group_velocity_controller']
assert len(matches)==1 and matches[0].state=='running' and matches[0].type=='care_velocity_controller/ExpiringJointVelocityController', matches
print('[READY] stamped command watchdog is the running actuator controller')
PY
  then
    echo "[ERROR] requested actuator watchdog is not running" >&2
    exit 1
  fi
fi

echo "[WAIT] validating measured Gazebo initial q against case initial_q"
if ! python3 - "${INITIAL_Q_TOL_RAD}" "${IQ1}" "${IQ2}" "${IQ3}" "${IQ4}" "${IQ5}" "${IQ6}" "${IQ7}" <<'PY'
import sys
import time
import rospy
from sensor_msgs.msg import JointState

tol=float(sys.argv[1])
target=[float(x) for x in sys.argv[2:9]]
names=['joint1','joint2','joint3','joint4','wrist_joint1','wrist_joint2','wrist_joint3']

rospy.init_node('careplanner_initial_q_validator', anonymous=True, disable_signals=True)
deadline=time.time()+8.0
last=None
while time.time()<deadline and not rospy.is_shutdown():
    try:
        msg=rospy.wait_for_message('/care_arm/joint_states', JointState, timeout=1.0)
    except rospy.ROSException:
        continue
    idx={n:i for i,n in enumerate(msg.name)}
    if not all(n in idx for n in names):
        continue
    q=[float(msg.position[idx[n]]) for n in names]
    err=max(abs(a-b) for a,b in zip(q,target))
    last=(q,err)
    if err<=tol:
        print('[INITIAL Q OK] measured={} target={} err_inf={:.6f} rad'.format(q,target,err))
        raise SystemExit(0)
if last is None:
    print('[ERROR] no complete joint state available for initial-q validation', file=sys.stderr)
else:
    print('[ERROR] initial q mismatch: measured={} target={} err_inf={:.6f} rad tol={:.6f}'.format(
        last[0],target,last[1],tol), file=sys.stderr)
raise SystemExit(2)
PY
then
  echo "[ERROR] Gazebo did not settle at requested initial_q before planner startup"
  tail -n 220 "${LOG}/gazebo.log" 2>/dev/null || true
  exit 1
fi

if [ "${REQUIRE_REAL_TOF_READINESS}" = "true" ]; then
  echo "[WAIT] eight real ToF clouds before planner startup"
  if ! python3 scripts/wait_for_phase_e_perception.py \
    --config "${TOF_FUSION_CONFIG_FILE}" --raw-only \
    --timeout "${PERCEPTION_READY_TIMEOUT_S}" --output "${OUT}/perception_raw_ready.json"; then
    echo "[ERROR] ToF cloud readiness failed; no task goal will be published"
    exit 2
  fi
fi

echo "[WAIT] validating Gazebo actual link/render poses against ROS TF"
POSE_AUDIT_JSON="${OUT}/startup_gazebo_tf_snapshot.json"
if ! python3 src/care_confidence_map/scripts/capture_static_gazebo_tf_snapshot.py \
  --output "${POSE_AUDIT_JSON}" \
  --base-frame base_link \
  --model-name care_arm \
  --raw-topic /link4_sensor2/tof/cloud \
  --samples 3 \
  --period 0.10 \
  --max-clouds 1 \
  > "${LOG}/startup_gazebo_tf_snapshot.log" 2>&1
then
  echo "[ERROR] startup Gazebo-vs-TF pose snapshot failed"
  cat "${LOG}/startup_gazebo_tf_snapshot.log" 2>/dev/null || true
  exit 1
fi
if ! python3 - "${POSE_AUDIT_JSON}" <<'PY'
import json, statistics, sys
d=json.load(open(sys.argv[1]))
watch=['link2','link4','link4_sensor2_tof_gz_link']
bad=[]
for name in watch:
    vals=[]
    for s in d.get('pose_samples',[]):
        v=s.get('links',{}).get(name,{})
        if 'delta_norm_m' in v:
            vals.append(1000.0*float(v['delta_norm_m']))
    med=statistics.median(vals) if vals else float('inf')
    print('[STARTUP POSE] {} median_delta_mm={:.3f}'.format(name,med))
    if med > 5.0:
        bad.append((name,med))
if bad:
    print('[ERROR] Gazebo/TF startup pose mismatch: {}'.format(bad), file=sys.stderr)
    raise SystemExit(2)
PY
then
  echo "[ERROR] refusing to start planner with inconsistent Gazebo render geometry"
  cat "${LOG}/startup_gazebo_tf_snapshot.log" 2>/dev/null || true
  exit 1
fi

setsid roslaunch egocentric_arm_planner c4_3_low_level_tracker.launch \
  primitive_tracking_guard:="${PRIMITIVE_TRACKING_GUARD}" \
  certified_tracking_margin_m:="${TRACKER_CERTIFIED_MARGIN_M}" \
  config_file:="${CONFIG_FILE}" input_trajectory:="${COMMITTED_TOPIC}" \
  output_velocity_command:="${TRACKER_DESIRED_TOPIC}" \
  use_acceleration_limiter:=true \
  rate_limiter_output_velocity_command:="${LIMITER_OUTPUT_TOPIC}" \
  rate_limiter_stamped_output_velocity_command:="${LIMITER_STAMPED_TOPIC}" \
  > "${LOG}/low_level_tracker.log" 2>&1 &
TRACKER_PID=$!

echo "[PER-SENSOR HYBRID] enabled=${PER_SENSOR_HYBRID_ENABLED} checkpoint=${PER_SENSOR_CHECKPOINT} branch_steps=${PER_SENSOR_BRANCH_ASCENT_STEPS} attempts=${PER_SENSOR_MAX_BRANCH_ATTEMPTS} LOS=${PER_SENSOR_REQUIRE_PRIMITIVE_LOS} high_witness_priority=${PER_SENSOR_HIGH_WITNESS_PRIORITY_ENABLED} high_witness_z_min=${PER_SENSOR_HIGH_WITNESS_Z_MIN}"

setsid bash -lc "source '${CONDA_SH}'; conda activate '${VISIBILITY_ENV}'; cd '${REPO}'; source devel/setup.bash; exec python -u src/care_visibility_cdf/scripts/vbc_deadline_waypoint_online_node.py _device:=${NCDF_DEVICE} _rate:=50.0 _enable_oracle_diagnostics:=${ENABLE_ORACLE_DIAGNOSTICS} _region_schedule_mode:='${REGION_SCHEDULE_MODE}' _predicted_trajectory_topic:='${VERIFY_TOPIC}' _safety_margin_s:=${SAFETY_MARGIN} _predicted_trajectory_timeout:=${PREDICTION_TIMEOUT} _target_cell_resolution:=0.05 _projection_iters:=10 _projection_damping:=0.5 _projection_epsilon_f:=0.03 _projection_max_step_norm:=0.25 _root_refine_iters:=12 _root_tolerance_f:=0.002 _ascent_steps:=1 _ascent_step_size:=0.05 _ascent_max_step_norm:=0.25 _adaptive_refinement_enabled:=${ADAPTIVE_REFINEMENT_ENABLED} _frontier_steering_enabled:=${FRONTIER_STEERING_ENABLED} _vbc_gated_frontier_step_enabled:=${VBC_GATED_FRONTIER_STEP_ENABLED} _frontier_step_inf:=${FRONTIER_STEP_INF} _frontier_vbc_escalation_enabled:=${FRONTIER_VBC_ESCALATION_ENABLED} _frontier_vbc_escalation_after:=${FRONTIER_VBC_ESCALATION_AFTER} _frontier_escalated_step_inf:=${FRONTIER_ESCALATED_STEP_INF} _blocker_push_max_sweep_s:=${BLOCKER_PUSH_MAX_SWEEP_S:-0.30} _blocker_confirmations:=${BLOCKER_CONFIRMATIONS:-2} _final_vbc_recovery_enabled:=${FINAL_VBC_RECOVERY_ENABLED} _final_vbc_recovery_feedback_topic:='${LOCAL_SCP_SUMMARY_TOPIC}' _execution_active_set_bundle_topic:='${EXECUTION_VBC_ACTIVE_SET_BUNDLE_TOPIC}' _candidate_replacement_enabled:=${CANDIDATE_REPLACEMENT_ENABLED:-false} _per_sensor_hybrid_enabled:=${PER_SENSOR_HYBRID_ENABLED} _per_sensor_checkpoint:='${PER_SENSOR_CHECKPOINT}' _per_sensor_self_filter_urdf:='${PER_SENSOR_SELF_FILTER_URDF}' _per_sensor_branch_ascent_steps:=${PER_SENSOR_BRANCH_ASCENT_STEPS} _per_sensor_branch_step_size:=${PER_SENSOR_BRANCH_STEP_SIZE} _per_sensor_branch_max_step_norm:=${PER_SENSOR_BRANCH_MAX_STEP_NORM} _per_sensor_max_branch_attempts:=${PER_SENSOR_MAX_BRANCH_ATTEMPTS} _per_sensor_min_conservative_g:=${PER_SENSOR_MIN_CONSERVATIVE_G} _per_sensor_require_primitive_los:=${PER_SENSOR_REQUIRE_PRIMITIVE_LOS} _per_sensor_allow_nominal_proposals:=${PER_SENSOR_ALLOW_NOMINAL_PROPOSALS} _per_sensor_high_witness_priority_enabled:=${PER_SENSOR_HIGH_WITNESS_PRIORITY_ENABLED} _per_sensor_high_witness_z_min:=${PER_SENSOR_HIGH_WITNESS_Z_MIN} _output_root:='${OUT}/projector_traces'" \
  > "${LOG}/waypoint_generator.log" 2>&1 &
GEN_PID=$!

READY=0
for _ in $(seq 1 120); do
  if grep -q "ONLINE WARMUP READY" "${LOG}/waypoint_generator.log" 2>/dev/null; then READY=1; break; fi
  if ! kill -0 "${GEN_PID}" 2>/dev/null; then break; fi
  sleep 0.25
done
if [ "${READY}" != "1" ]; then
  echo "[ERROR] online waypoint generator warm-up not ready"
  tail -n 160 "${LOG}/waypoint_generator.log" || true
  exit 1
fi

echo "[MODE] region_schedule_mode=${REGION_SCHEDULE_MODE}"

setsid roslaunch egocentric_arm_planner phaseC4_4_verified_regime_planner.launch \
  fixed_start_recovery_enabled:="${FIXED_START_RECOVERY_ENABLED}" \
  fixed_start_rebase_reaudit_enabled:="${FIXED_START_REBASE_REAUDIT_ENABLED}" \
  summary_state_clock_coherent:="${SUMMARY_STATE_CLOCK_COHERENT}" \
  rejection_snapshot_dir:="${OUT}/rejection_snapshots" \
  config_file:="${CONFIG_FILE}" \
  confidence_map_config_file:="${CONFIDENCE_MAP_CONFIG_FILE}" \
  confidence_query_dedicated_queue:="${CONFIDENCE_QUERY_DEDICATED_QUEUE}" \
  body_prior_geometry_backend:="${BODY_PRIOR_GEOMETRY_BACKEND}" \
  geometry_backend:="${GEOMETRY_BACKEND}" \
  "${BODY_SAMPLES_LAUNCH_ARGS[@]}" \
  diagnostic_geometry_backend:="${DIAGNOSTIC_GEOMETRY_BACKEND}" \
  tof_fusion_config_file:="${TOF_FUSION_CONFIG_FILE}" \
  tof_fusion_enabled:="${TOF_FUSION_ENABLED}" \
  runtime_self_hit_rviz_diag_enabled:="${RUNTIME_SELF_HIT_RVIZ_DIAG_ENABLED}" \
  waypoint_weight:="${CARE_WEIGHT}" \
  vbc_min_margin_s:="${SAFETY_MARGIN}" \
  selector_predicted_trajectory_timeout:="${PREDICTION_TIMEOUT}" \
  trajectory_risk_input_topic:="${TRAJECTORY_RISK_INPUT_TOPIC}" \
  trajectory_risk_refresh_body_prior_before_query:="${TRAJECTORY_RISK_REFRESH_BODY_PRIOR_BEFORE_QUERY}" \
  forbidden_space_pair_publish_enabled:="${FORBIDDEN_SPACE_PAIR_PUBLISH_ENABLED}" \
  forbidden_space_pair_topic:="${FORBIDDEN_SPACE_PAIR_TOPIC}" \
  forbidden_space_confidence_threshold:="${FORBIDDEN_SPACE_CONFIDENCE_THRESHOLD}" \
  cdf_shadow_enabled:="${CDF_SHADOW_ENABLED}" \
  cdf_shadow_safety_margin:="${CDF_SHADOW_SAFETY_MARGIN}" \
  cdf_shadow_trust_region_q_inf:="${CDF_SHADOW_TRUST_REGION_Q_INF}" \
  cdf_shadow_constraint_horizon_steps:="${CDF_SHADOW_HORIZON_STEPS}" \
  cdf_shadow_snapshot_timeout:="${CDF_SHADOW_SNAPSHOT_TIMEOUT}" \
  cdf_shadow_constraint_batch_topic:="${CDF_SHADOW_CONSTRAINT_BATCH_TOPIC}" \
  cdf_shadow_prediction_topic:="${CDF_SHADOW_PREDICTION_TOPIC}" \
  cdf_shadow_summary_topic:="${CDF_SHADOW_SUMMARY_TOPIC}" \
  cdf_selector_enabled:="${CDF_SELECTOR_ENABLED}" \
  cdf_selector_gpu_socket:="${CDF_SELECTOR_GPU_SOCKET}" \
  cdf_selector_output_jsonl:="${CDF_SELECTOR_OUTPUT_JSONL}" \
  cdf_selector_rate:="${CDF_SELECTOR_RATE}" \
  cdf_selector_map_resolution:="${CDF_SELECTOR_MAP_RESOLUTION}" \
  cdf_selector_proximity_margin:="${CDF_SELECTOR_PROXIMITY_MARGIN}" \
  cdf_selector_max_pairs_per_step:="${CDF_SELECTOR_MAX_PAIRS_PER_STEP}" \
  cdf_selector_signed_zero_band:="${CDF_SELECTOR_SIGNED_ZERO_BAND}" \
  cdf_shadow_vbc_audit_enabled:="${CDF_SHADOW_VBC_AUDIT_ENABLED}" \
  cdf_shadow_vbc_event_driven_eval:="${CDF_SHADOW_VBC_EVENT_DRIVEN_EVAL}" \
  cdf_shadow_vbc_summary_topic:="${CDF_SHADOW_VBC_SUMMARY_TOPIC}" \
  use_local_sparse_scp:="${USE_LOCAL_SPARSE_SCP}" \
  raw_mpc_trajectory_topic:="${RAW_PLANNER_TOPIC}" \
  final_executable_gcdf_enabled:="${FINAL_EXECUTABLE_GCDF_ENABLED}" \
  final_gcdf_safety_margin:="${FINAL_GCDF_SAFETY_MARGIN}" \
  committed_continuation_enabled:="${COMMITTED_CONTINUATION_ENABLED}" \
  execution_audit_stream_enabled:="${EXECUTION_AUDIT_STREAM_ENABLED}" \
  execution_vbc_trajectory_topic:="${EXECUTION_VBC_TRAJECTORY_TOPIC}" \
  execution_vbc_event_driven_eval:="${EXECUTION_VBC_EVENT_DRIVEN_EVAL}" \
  verification_tcp_nodelay:="${VERIFICATION_TCP_NODELAY}" \
  vbc_confidence_query_persistent:="${VBC_CONFIDENCE_QUERY_PERSISTENT}" \
  execution_gcdf_audit_enabled:="${EXECUTION_GCDF_AUDIT_ENABLED}" \
  execution_gcdf_warning_margin:="${EXECUTION_GCDF_WARNING_MARGIN}" \
  execution_gcdf_hard_margin:="${EXECUTION_GCDF_HARD_MARGIN}" \
  execution_gcdf_stale_timeout_s:="${EXECUTION_GCDF_STALE_TIMEOUT_S}" \
  gcdf_body_inflation_m:="${GCDF_BODY_INFLATION_M}" \
  gcdf_geometry_backend:="${GCDF_GEOMETRY_BACKEND}" \
  probe_single_flight_enabled:="${PROBE_SINGLE_FLIGHT_ENABLED}" \
  commit_pipeline_candidate_topic:="${COMMIT_PIPELINE_CANDIDATE_TOPIC}" \
  probe_single_flight_summary_topic:="${PROBE_SINGLE_FLIGHT_SUMMARY_TOPIC}" \
  local_scp_candidate_trajectory_topic:="${LOCAL_SCP_CANDIDATE_TOPIC}" \
  local_scp_summary_topic:="${LOCAL_SCP_SUMMARY_TOPIC}" \
  local_scp_replan_request_topic:="${LOCAL_SCP_REPLAN_TOPIC}" \
  local_scp_gpu_socket:="${LOCAL_SCP_GPU_SOCKET}" \
  local_scp_selector_jsonl:="${LOCAL_SCP_SELECTOR_JSONL}" \
  local_scp_proximity_margin:="${LOCAL_SCP_PROXIMITY_MARGIN}" \
  vbc_swept_volume_margin_m:="${VBC_SWEPT_VOLUME_MARGIN_M}" \
  execution_vbc_swept_volume_margin_m:="${EXECUTION_VBC_SWEPT_VOLUME_MARGIN_M}" \
  vbc_continuous_motion_bound_enabled:="${VBC_CONTINUOUS_MOTION_BOUND_ENABLED}" \
  vbc_geometry_backend:="${VBC_GEOMETRY_BACKEND}" \
  repair_prefix_verification_enabled:="${REPAIR_PREFIX_VERIFY}" \
  repair_execution_prefix_s:="${REPAIR_PREFIX_S}" \
  probe_execution_prefix_s:="${PROBE_PREFIX_S}" \
  smooth_handoff_enabled:="${SMOOTH_HANDOFF_ENABLED}" \
  repair_brake_dt_s:="${REPAIR_BRAKE_DT_S}" \
  repair_hold_s:="${REPAIR_HOLD_S}" \
  cycle_recovery_enabled:="${CYCLE_RECOVERY_ENABLED}" \
  candidate_unsafe_required:="${CANDIDATE_UNSAFE_REQUIRED}" \
  execution_unsafe_required:="${EXECUTION_UNSAFE_REQUIRED}" \
  probe_safe_commits_required:="${PROBE_SAFE_COMMITS}" \
  trial_label:="${CASE_ID}_c4_4_verified_regime" log_output_root:="${OUT}" \
  goal_x:="${GX}" goal_y:="${GY}" goal_z:="${GZ}" \
  goal_qx:="${GQX}" goal_qy:="${GQY}" goal_qz:="${GQZ}" goal_qw:="${GQW}" \
  > "${LOG}/controlled.log" 2>&1 &
CONTROL_PID=$!

READY=0
for _ in $(seq 1 400); do
  NODES="$(rosnode list 2>/dev/null || true)"
  COMMON_READY=0
  BACKEND_READY=0
  CDF_READY=1

  if echo "${NODES}" | grep -q '^/trajectory_execution_manager_node$' && \
     echo "${NODES}" | grep -q '^/joint_velocity_rate_limiter$' && \
     echo "${NODES}" | grep -q '^/optimized_trajectory_continuity$' && \
     echo "${NODES}" | grep -q '^/trajectory_vbc_selector_node$' && \
     echo "${NODES}" | grep -q '^/execution_vbc_audit/trajectory_vbc_selector_node$' && \
     echo "${NODES}" | grep -q '^/c4_4_verified_regime_manager$' && \
     echo "${NODES}" | grep -q '^/phase_b2_controlled_trial$' && \
     echo "${NODES}" | grep -q '^/vbc_execution_reference_gate$'; then
    COMMON_READY=1
  fi

  if [ "${USE_LOCAL_SPARSE_SCP}" = "true" ]; then
    if echo "${NODES}" | grep -q '^/local_sparse_scp_planner_node$' && \
       echo "${NODES}" | grep -Fxq "/local_scp_pair_export/${GCDF_EXPORT_NODE}" && \
       echo "${NODES}" | grep -q '^/c5_4_local_scp_cdf_selector$'; then
      BACKEND_READY=1
    fi
  else
    if echo "${NODES}" | grep -q '^/velocity_qp_mpc_waypoint_node$'; then
      BACKEND_READY=1
    fi
  fi

  if [ "${CDF_SELECTOR_ENABLED}" = "true" ]; then
    if ! echo "${NODES}" | grep -q '^/c5_3a_cpp_forbidden_voxel_gpu_shadow$'; then
      CDF_READY=0
    fi
  fi

  if [ "${CDF_SHADOW_VBC_AUDIT_ENABLED}" = "true" ]; then
    if ! echo "${NODES}" | grep -q '^/cdf_shadow_vbc/trajectory_vbc_selector_node$'; then
      CDF_READY=0
    fi
  fi

  if [ "${FINAL_EXECUTABLE_GCDF_ENABLED}" = "true" ]; then
    if ! echo "${NODES}" | grep -Fxq "/final_executable_gcdf_pair_export/${GCDF_EXPORT_NODE}"; then
      CDF_READY=0
    fi
  fi

  if [ "${PROBE_SINGLE_FLIGHT_ENABLED}" = "true" ]; then
    if ! echo "${NODES}" | grep -q '^/probe_single_flight_gate$'; then
      CDF_READY=0
    fi
  fi

  if [ "${TOF_FUSION_ENABLED}" = "true" ]; then
    if ! echo "${NODES}" | grep -q '^/tof_fusion_self_filter$'; then
      CDF_READY=0
    fi
  fi

  if [ "${EXECUTION_GCDF_AUDIT_ENABLED}" = "true" ]; then
    if ! echo "${NODES}" | grep -q '^/execution_gcdf_audit/measured_state_trajectory$' || \
       ! echo "${NODES}" | grep -Fxq "/execution_gcdf_audit/${GCDF_EXPORT_NODE}" || \
       ! echo "${NODES}" | grep -q '^/execution_gcdf_audit/safety_monitor$'; then
      CDF_READY=0
    fi
  fi

  if [ "${COMMON_READY}" = "1" ] &&
     [ "${BACKEND_READY}" = "1" ] &&
     [ "${CDF_READY}" = "1" ]; then
    READY=1
    break
  fi
  sleep 0.1
done

if [ "${READY}" != "1" ]; then
  echo "[ERROR] required planner/controller nodes did not all start"
  echo "[DEBUG] USE_LOCAL_SPARSE_SCP=${USE_LOCAL_SPARSE_SCP}"
  echo "[DEBUG] CDF_SELECTOR_ENABLED=${CDF_SELECTOR_ENABLED}"
  echo "[DEBUG] CDF_SHADOW_VBC_AUDIT_ENABLED=${CDF_SHADOW_VBC_AUDIT_ENABLED}"
  rosnode list 2>/dev/null || true
  tail -n 320 "${LOG}/controlled.log" || true
  exit 1
fi

if [ "${REQUIRE_REAL_TOF_READINESS}" = "true" ]; then
  echo "[WAIT] real ToF fusion and nonempty map rays before benchmark arm"
  if ! python3 scripts/wait_for_phase_e_perception.py \
    --config "${TOF_FUSION_CONFIG_FILE}" --timeout "${PERCEPTION_READY_TIMEOUT_S}" \
    --output "${OUT}/perception_ready.json"; then
    echo "[ERROR] Perception readiness failed; no task goal will be published"
    exit 2
  fi
fi

if rosnode list | grep -q '^/predicted_vbc_recovery_guard$'; then
  echo "[ERROR] legacy predicted_vbc_recovery_guard unexpectedly running"
  exit 1
fi

expect_rosparam_bool() {
  local name="$1"
  local expected="$2"
  local actual
  actual="$(rosparam get "${name}" 2>/dev/null || true)"
  actual="$(echo "${actual}" | tr '[:upper:]' '[:lower:]' | xargs)"
  if [ "${actual}" != "${expected}" ]; then
    echo "[ERROR] runtime semantic mismatch: ${name}=${actual:-missing}, expected=${expected}"
    tail -n 220 "${LOG}/controlled.log" || true
    exit 1
  fi
}

expect_rosparam_bool /optimized_trajectory_continuity/final_gcdf_enabled "${FINAL_EXECUTABLE_GCDF_ENABLED}"
expect_rosparam_bool /local_sparse_scp_planner_node/local_planner/fixed_start_recovery_enabled "${FIXED_START_RECOVERY_ENABLED}"
expect_rosparam_bool /optimized_trajectory_continuity/fixed_start_rebase_reaudit_enabled "${FIXED_START_REBASE_REAUDIT_ENABLED}"
expect_rosparam_bool /trajectory_vbc_selector_node/trajectory_vbc/fixed_start_rebase_reaudit_enabled "${FIXED_START_REBASE_REAUDIT_ENABLED}"
expect_rosparam_bool /optimized_trajectory_continuity/summary_state_clock_coherent "${SUMMARY_STATE_CLOCK_COHERENT}"
expect_rosparam_bool /optimized_trajectory_continuity/continuation_enabled "${COMMITTED_CONTINUATION_ENABLED}"
expect_rosparam_bool /optimized_trajectory_continuity/execution_audit_enabled "${EXECUTION_AUDIT_STREAM_ENABLED}"
expect_rosparam_bool /optimized_trajectory_continuity/cycle_recovery_enabled "${CYCLE_RECOVERY_ENABLED}"
expect_rosparam_bool /optimized_trajectory_continuity/candidate_admission_enabled "${PROBE_SINGLE_FLIGHT_ENABLED}"
REPAIR_EXECUTABLE_VIEW_ENABLED=false
if [ "${VBC_GEOMETRY_BACKEND}" = "primitive" ] && { [ "${REPAIR_PREFIX_VERIFY}" = "true" ] || [ "${REPAIR_PREFIX_VERIFY}" = "1" ]; }; then
  REPAIR_EXECUTABLE_VIEW_ENABLED=true
fi
expect_rosparam_bool /optimized_trajectory_continuity/repair_projection_consistent_dispatch_enabled "${REPAIR_EXECUTABLE_VIEW_ENABLED}"
REPAIR_PREFIX_BINDING_ENABLED=false
if [ "${REPAIR_EXECUTABLE_VIEW_ENABLED}" = "true" ] && [ "${PROBE_SINGLE_FLIGHT_ENABLED}" = "true" ]; then
  REPAIR_PREFIX_BINDING_ENABLED=true
fi
expect_rosparam_bool /optimized_trajectory_continuity/repair_prefix_binding_enabled "${REPAIR_PREFIX_BINDING_ENABLED}"
if [ "${PROBE_SINGLE_FLIGHT_ENABLED}" = "true" ]; then
  expect_rosparam_bool /probe_single_flight_gate/repair_prefix_binding_enabled "${REPAIR_PREFIX_BINDING_ENABLED}"
fi
if [ "${USE_LOCAL_SPARSE_SCP}" = "true" ]; then
  expect_rosparam_bool /local_sparse_scp_planner_node/local_planner/repair_executable_view/enabled "${REPAIR_EXECUTABLE_VIEW_ENABLED}"
  expect_rosparam_bool /local_sparse_scp_planner_node/local_planner/repair_prefix_binding/enabled "${REPAIR_PREFIX_BINDING_ENABLED}"
  if [ "${REPAIR_EXECUTABLE_VIEW_ENABLED}" = "true" ]; then
    python3 - <<'PY'
import rospy
rospy.init_node('repair_executable_contract_preflight', anonymous=True, disable_signals=True)
p='/local_sparse_scp_planner_node/local_planner/repair_executable_view/'
c='/optimized_trajectory_continuity/'
for key,other in [('prefix_s','repair_execution_prefix_s'),('brake_dt_s','repair_brake_dt_s'),
                  ('max_brake_steps','repair_brake_max_steps'),('acceleration_limits','repair_acceleration_limits'),
                  ('cycle_enabled','cycle_recovery_enabled'),('cycle_prefixes_s','cycle_recovery_prefixes_s')]:
    if rospy.get_param(p+key) != rospy.get_param(c+other):
        raise SystemExit('Planner/executor construction mismatch: '+key)
PY
  fi
fi

if [ "${PROBE_SINGLE_FLIGHT_ENABLED}" = "true" ]; then
  expect_rosparam_bool /probe_single_flight_gate/candidate_admission_enabled "true"
  if ! rosnode list | grep -q '^/probe_single_flight_gate$'; then
    echo "[ERROR] C5.9 probe_single_flight requested but node is missing"
    exit 1
  fi
fi

echo "[RUNTIME] final_gcdf=${FINAL_EXECUTABLE_GCDF_ENABLED} continuation=${COMMITTED_CONTINUATION_ENABLED} execution_audit=${EXECUTION_AUDIT_STREAM_ENABLED} probe_single_flight=${PROBE_SINGLE_FLIGHT_ENABLED}"
echo "[PHASE E] tof_fusion=${TOF_FUSION_ENABLED} runtime_self_hit_rviz_diag=${RUNTIME_SELF_HIT_RVIZ_DIAG_ENABLED} confidence_map_config=${CONFIDENCE_MAP_CONFIG_FILE}"
echo "[BODY PRIOR A/B] main_trajectory_risk_refresh=${TRAJECTORY_RISK_REFRESH_BODY_PRIOR_BEFORE_QUERY}; local/final/execution exporters remain false"
echo "[PHASE E5] execution_gcdf=${EXECUTION_GCDF_AUDIT_ENABLED} warn=${EXECUTION_GCDF_WARNING_MARGIN} hard=${EXECUTION_GCDF_HARD_MARGIN} stale=${EXECUTION_GCDF_STALE_TIMEOUT_S} body_inflation=${GCDF_BODY_INFLATION_M}"
echo "[MARGIN SPLIT] candidate VBC swept margin=${VBC_SWEPT_VOLUME_MARGIN_M} m; execution VBC swept margin=${EXECUTION_VBC_SWEPT_VOLUME_MARGIN_M} m; GCDF proximity margin=${LOCAL_SCP_PROXIMITY_MARGIN} m"
echo "[MARGIN SPLIT] tracker certified body-envelope threshold=${TRACKER_CERTIFIED_MARGIN_M} m"

RUNTIME_BRANCH="$(git branch --show-current)"
RUNTIME_HEAD="$(git rev-parse HEAD)"
RUNTIME_FINAL_GCDF="$(rosparam get /optimized_trajectory_continuity/final_gcdf_enabled)"
RUNTIME_CONTINUATION="$(rosparam get /optimized_trajectory_continuity/continuation_enabled)"
RUNTIME_EXEC_AUDIT="$(rosparam get /optimized_trajectory_continuity/execution_audit_enabled)"
RUNTIME_PROBE_NODE_COUNT="$(rosnode list | grep -c '^/probe_single_flight_gate$' || true)"

cat > "${OUT}/runtime_semantics.txt" <<EOF
branch=${RUNTIME_BRANCH}
head=${RUNTIME_HEAD}
case_id=${CASE_ID}
run_id=${RUN_ID:-${CASE_ID}}
initial_q=[${IQ1},${IQ2},${IQ3},${IQ4},${IQ5},${IQ6},${IQ7}]
initial_q_tolerance_rad=${INITIAL_Q_TOL_RAD}
gazebo_gui=${GAZEBO_GUI}
use_rviz=${USE_RVIZ}
world_file=${WORLD_FILE}
confidence_map_config_file=${CONFIDENCE_MAP_CONFIG_FILE}
confidence_query_dedicated_queue=${CONFIDENCE_QUERY_DEDICATED_QUEUE}
body_prior_geometry_backend=${BODY_PRIOR_GEOMETRY_BACKEND}
geometry_backend=${GEOMETRY_BACKEND}
body_samples_file=${BODY_SAMPLES_FILE}
diagnostic_geometry_backend=${DIAGNOSTIC_GEOMETRY_BACKEND}
tof_fusion_enabled=${TOF_FUSION_ENABLED}
runtime_self_hit_rviz_diag_enabled=${RUNTIME_SELF_HIT_RVIZ_DIAG_ENABLED}
main_trajectory_risk_refresh_body_prior_before_query=${TRAJECTORY_RISK_REFRESH_BODY_PRIOR_BEFORE_QUERY}
execution_gcdf_audit_enabled=${EXECUTION_GCDF_AUDIT_ENABLED}
execution_gcdf_warning_margin=${EXECUTION_GCDF_WARNING_MARGIN}
execution_gcdf_hard_margin=${EXECUTION_GCDF_HARD_MARGIN}
execution_gcdf_stale_timeout_s=${EXECUTION_GCDF_STALE_TIMEOUT_S}
gcdf_body_inflation_m=${GCDF_BODY_INFLATION_M}
gcdf_geometry_backend=${GCDF_GEOMETRY_BACKEND}
use_local_sparse_scp=${USE_LOCAL_SPARSE_SCP}
repair_executable_view_enabled=${REPAIR_EXECUTABLE_VIEW_ENABLED}
local_scp_proximity_margin_m=${LOCAL_SCP_PROXIMITY_MARGIN}
vbc_swept_volume_margin_m=${VBC_SWEPT_VOLUME_MARGIN_M}
execution_vbc_swept_volume_margin_m=${EXECUTION_VBC_SWEPT_VOLUME_MARGIN_M}
vbc_continuous_motion_bound_enabled=${VBC_CONTINUOUS_MOTION_BOUND_ENABLED}
tracker_certified_margin_m=${TRACKER_CERTIFIED_MARGIN_M}
actuator_command_watchdog=${ACTUATOR_COMMAND_WATCHDOG}
stop_shadow_enabled=${STOP_SHADOW_ENABLED}
stop_shadow_rate_hz=${STOP_SHADOW_RATE}
stop_shadow_protocol=content_snapshot_then_recheck_v2
stop_shadow_runtime_admission=false
limiter_output_topic=${LIMITER_OUTPUT_TOPIC}
limiter_stamped_topic=${LIMITER_STAMPED_TOPIC}
actuator_applied_command_topic=${ACTUATOR_TOPIC}
primitive_tracking_guard=${PRIMITIVE_TRACKING_GUARD}
fixed_start_recovery_enabled=${FIXED_START_RECOVERY_ENABLED}
fixed_start_rebase_reaudit_enabled=${FIXED_START_REBASE_REAUDIT_ENABLED}
summary_state_clock_coherent=${SUMMARY_STATE_CLOCK_COHERENT}
vbc_geometry_backend=${VBC_GEOMETRY_BACKEND}
raw_planner_topic=${RAW_PLANNER_TOPIC}
record_audited_candidates=${RECORD_AUDITED_CANDIDATES:-false}
commit_pipeline_candidate_topic=${COMMIT_PIPELINE_CANDIDATE_TOPIC}
final_gcdf_enabled=${RUNTIME_FINAL_GCDF}
continuation_enabled=${RUNTIME_CONTINUATION}
execution_audit_enabled=${RUNTIME_EXEC_AUDIT}
execution_vbc_trajectory_topic=${EXECUTION_VBC_TRAJECTORY_TOPIC}
execution_vbc_event_driven_eval=${EXECUTION_VBC_EVENT_DRIVEN_EVAL}
execution_vbc_active_set_bundle_topic=${EXECUTION_VBC_ACTIVE_SET_BUNDLE_TOPIC}
verification_tcp_nodelay=${VERIFICATION_TCP_NODELAY}
vbc_confidence_query_persistent=${VBC_CONFIDENCE_QUERY_PERSISTENT}
cdf_shadow_vbc_event_driven_eval=${CDF_SHADOW_VBC_EVENT_DRIVEN_EVAL}
probe_single_flight_enabled=${PROBE_SINGLE_FLIGHT_ENABLED}
probe_single_flight_node=${RUNTIME_PROBE_NODE_COUNT}
probe_single_flight_input_topic=${RAW_PLANNER_TOPIC}
probe_single_flight_output_topic=${COMMIT_PIPELINE_CANDIDATE_TOPIC}
continuity_input_topic=${COMMIT_PIPELINE_CANDIDATE_TOPIC}
candidate_admission_enabled=${PROBE_SINGLE_FLIGHT_ENABLED}
candidate_admission_transfer_topic=${COMMIT_PIPELINE_CANDIDATE_TOPIC}/transfer
candidate_admission_status_topic=${COMMIT_PIPELINE_CANDIDATE_TOPIC}/admission_status
probe_single_flight_wiring_distinct=$([ "${RAW_PLANNER_TOPIC}" != "${COMMIT_PIPELINE_CANDIDATE_TOPIC}" ] && echo 1 || echo 0)
probe_repair_requires_visibility_obligation=true
adaptive_refinement_enabled=${ADAPTIVE_REFINEMENT_ENABLED}
adaptive_refinement_policy=coarse_default_refine_learned_incompatible_dependency_cycle_once
frontier_steering_enabled=${FRONTIER_STEERING_ENABLED}
vbc_gated_frontier_step_enabled=${VBC_GATED_FRONTIER_STEP_ENABLED}
frontier_vbc_escalation_enabled=${FRONTIER_VBC_ESCALATION_ENABLED}
frontier_vbc_escalation_after=${FRONTIER_VBC_ESCALATION_AFTER}
frontier_escalated_step_inf=${FRONTIER_ESCALATED_STEP_INF}
per_sensor_hybrid_enabled=${PER_SENSOR_HYBRID_ENABLED}
per_sensor_allow_nominal_proposals=${PER_SENSOR_ALLOW_NOMINAL_PROPOSALS}
final_vbc_recovery_enabled=${FINAL_VBC_RECOVERY_ENABLED}
per_sensor_checkpoint=${PER_SENSOR_CHECKPOINT}
candidate_replacement_enabled=${CANDIDATE_REPLACEMENT_ENABLED:-false}
per_sensor_branch_ascent_steps=${PER_SENSOR_BRANCH_ASCENT_STEPS}
per_sensor_branch_step_size=${PER_SENSOR_BRANCH_STEP_SIZE}
per_sensor_branch_max_step_norm=${PER_SENSOR_BRANCH_MAX_STEP_NORM}
per_sensor_max_branch_attempts=${PER_SENSOR_MAX_BRANCH_ATTEMPTS}
per_sensor_min_conservative_g=${PER_SENSOR_MIN_CONSERVATIVE_G}
per_sensor_require_primitive_los=${PER_SENSOR_REQUIRE_PRIMITIVE_LOS}
per_sensor_high_witness_priority_enabled=${PER_SENSOR_HIGH_WITNESS_PRIORITY_ENABLED}
per_sensor_high_witness_z_min=${PER_SENSOR_HIGH_WITNESS_Z_MIN}
recording_profile=${RECORDING_PROFILE}
local_cdf_pair_audit_enabled=${LOCAL_CDF_PAIR_AUDIT_ENABLED}
probe_solver_failure_uses_blocker_rediscovery=true
probe_vbc_unsafe_uses_blocker_rediscovery=true
probe_final_gcdf_unsafe_uses_direct_recovery_evidence=true
phase_e4_occupied_gcdf_never_creates_visibility_obligation=true
final_gcdf_recovery_trajectory_topic=/care_planner/final_gcdf/recovery_trajectory
final_gcdf_recovery_event_topic=/care_planner/final_gcdf/recovery_visibility_event
EOF

record_topic() {
  local topic="$1"; local path="$2"
  local rec_name="phase_e_record_${#REC_PIDS[@]}"
  setsid bash -lc "source '${REPO}/devel/setup.bash'; exec rostopic echo -p '${topic}' __name:=${rec_name}" > "${path}" 2>&1 &
  REC_PIDS+=("$!")
  REC_NAMES+=("/${rec_name}")
}
if [ "${RECORDING_PROFILE}" = "self_filter_perf" ]; then
  echo "[RECORDING] profile=self_filter_perf (lean perception/safety set)"
  if [ "${TOF_FUSION_ENABLED}" = "true" ]; then
    record_topic /care_planner/perception/tof_fusion_summary "${OUT}/tof_fusion_summary.csv"
    record_topic /care_planner/confidence_map/e3_summary "${OUT}/e3_summary.csv"
  fi
  if [ "${EXECUTION_GCDF_AUDIT_ENABLED}" = "true" ]; then
    record_topic /care_planner/execution_gcdf/safety_summary "${OUT}/execution_gcdf_safety_summary.csv"
    record_topic /care_planner/execution_gcdf/hard_hold "${OUT}/execution_gcdf_hard_hold.csv"
  fi
  # Keep joint states only so an intermittent occupied blocker can still be
  # reconstructed at its exact robot pose. Regime/local-planner/tracker logs
  # are intentionally omitted from this perception performance profile.
  record_topic /care_arm/joint_states "${OUT}/joint_states.csv"
else
  echo "[RECORDING] profile=full"
  record_topic /care_planner/execution/nominal_progress_summary "${OUT}/nominal_progress_summary.csv"
  record_topic "${CANDIDATE_VBC_TOPIC}" "${OUT}/candidate_vbc_summary.csv"
  record_topic "${VERIFY_TOPIC}/initial_shell_context" "${OUT}/candidate_vbc_context.csv"
  record_topic "${VERIFY_TOPIC}/protocol_status" "${OUT}/candidate_vbc_protocol_status.csv"
  record_topic "${EXECUTION_VBC_TOPIC}" "${OUT}/execution_vbc_summary.csv"
  record_topic /care_planner/trajectory_risk/vbc_active_set_bundle "${OUT}/candidate_vbc_active_set_bundle.csv"
  record_topic "${EXECUTION_VBC_ACTIVE_SET_BUNDLE_TOPIC}" "${OUT}/execution_vbc_active_set_bundle.csv"
  record_topic "${REGIME_TOPIC}" "${OUT}/regime_summary.csv"
  record_topic /care_planner/c4_4/probe_active "${OUT}/probe_active.csv"
  record_topic /care_planner/local_planner/task_infeasible "${OUT}/task_infeasible.csv"
  record_topic /care_planner/local_planner/task_obstacle_blocked "${OUT}/task_obstacle_blocked.csv"
  record_topic /care_planner/local_planner/task_uncertified "${OUT}/task_uncertified.csv"
  record_topic /phase_b2_controlled_trial/summary "${OUT}/broker_summary.csv"
  record_topic /care_planner/active_sensing/visibility_waypoint_summary "${OUT}/waypoint_summary.csv"
  record_topic "${SCHEDULE_SUMMARY_TOPIC}" "${OUT}/waypoint_schedule_summary.csv"
  record_topic "${SCHEDULE_TOPIC}" "${OUT}/waypoint_schedule.csv"
  record_topic /care_planner/execution/gate_summary "${OUT}/gate_summary.csv"
  record_topic /care_planner/active_sensing/visibility_acquisition_summary "${OUT}/visibility_acquisition_summary.csv"
  record_topic /care_planner/active_sensing/visibility_acquisition_complete "${OUT}/visibility_acquisition_complete.csv"
  if [ "${TOF_FUSION_ENABLED}" = "true" ]; then
    record_topic /care_planner/perception/tof_fusion_summary "${OUT}/tof_fusion_summary.csv"
    record_topic /care_planner/confidence_map/e3_summary "${OUT}/e3_summary.csv"
  fi
  if [ "${EXECUTION_GCDF_AUDIT_ENABLED}" = "true" ]; then
    record_topic /care_planner/execution_gcdf/selector_summary "${OUT}/execution_gcdf_selector_summary.csv"
    record_topic /care_planner/execution_gcdf/safety_summary "${OUT}/execution_gcdf_safety_summary.csv"
    record_topic /care_planner/execution_gcdf/hard_hold "${OUT}/execution_gcdf_hard_hold.csv"
  fi
  record_topic /care_planner/active_sensing/blocker_stack_summary "${OUT}/blocker_stack_summary.csv"
  record_topic /care_planner/active_sensing/visibility_frontier_summary "${OUT}/visibility_frontier_summary.csv"
  record_topic /care_planner/active_sensing/visibility_frontier_target "${OUT}/visibility_frontier_target.csv"
  record_topic /care_planner/active_sensing/visibility_guidance "${OUT}/visibility_guidance.csv"
  record_topic /care_planner/trajectory_risk/force_bootstrap "${OUT}/force_bootstrap.csv"
  record_topic /care_planner/final_gcdf/risk/summary "${OUT}/final_gcdf_risk_summary.csv"
  record_topic /care_planner/final_gcdf/selector_summary "${OUT}/final_gcdf_selector_summary.csv"
  record_topic /care_planner/final_gcdf/recovery_visibility_event "${OUT}/final_gcdf_recovery_event.csv"
  record_topic "${PROBE_SINGLE_FLIGHT_SUMMARY_TOPIC}" "${OUT}/probe_single_flight_summary.csv"
  if [ "${PROBE_SINGLE_FLIGHT_ENABLED}" = "true" ]; then
    record_topic "${COMMIT_PIPELINE_CANDIDATE_TOPIC}/admission_status" "${OUT}/candidate_admission_status.csv"
    record_topic /care_planner/repair_prefix_selection "${OUT}/repair_prefix_selection.csv"
  fi
  if [ "${USE_LOCAL_SPARSE_SCP}" = "true" ]; then
    record_topic "${LOCAL_SCP_SUMMARY_TOPIC}" "${OUT}/local_planner_summary.csv"
    record_topic /care_planner/local_planner/cdf_selector_summary "${OUT}/local_cdf_selector_summary.csv"
    record_topic /care_planner/local_planner/scp_query_trajectory "${OUT}/local_gcdf_query.csv"
    record_topic /care_planner/local_planner/body_sweep_anchors/geometry_summary "${OUT}/local_gcdf_geometry_summary.csv"
    record_topic "${LOCAL_SCP_SUMMARY_TOPIC}/witness" "${OUT}/local_witness_diagnostics.csv"
    record_topic /care_planner/local_planner/cdf_selector_summary/witness "${OUT}/local_witness_selector_diagnostics.csv"
    if [ "${LOCAL_CDF_PAIR_AUDIT_ENABLED}" = "true" ] ||
       [ "${LOCAL_CDF_PAIR_AUDIT_ENABLED}" = "1" ]; then
      # These are the exact CollisionCDFConstraintBatch messages consumed by
      # the local SCP and final verification gates. They are deliberately
      # recorded only for an audit run to avoid perturbing the 10 Hz loop.
      record_topic /care_planner/local_planner/cdf_constraint_batch "${OUT}/local_gcdf_constraint_batch.csv"
      record_topic /care_planner/final_gcdf/constraint_batch "${OUT}/final_gcdf_constraint_batch.csv"
    fi
    record_topic "${LOCAL_SCP_SUMMARY_TOPIC}" "${OUT}/mpc_summary.csv"
  else
    record_topic /velocity_qp_mpc_waypoint_node/summary "${OUT}/mpc_summary.csv"
  fi
  record_topic /care_planner/execution/tracker_summary "${OUT}/tracker_summary.csv"
  record_topic /care_planner/execution/audit_identity "${OUT}/execution_audit_identity.csv"
  record_topic /care_planner/execution/vbc_stop_request "${OUT}/execution_vbc_stop_request.csv"
  record_topic /care_planner/optimized_trajectory_summary "${OUT}/commit_summary.csv"
  record_topic /care_planner/verification_outcome "${OUT}/verification_outcome.csv"
  record_topic /care_planner/local_planner/observation_candidate_identity "${OUT}/observation_candidate_identity.csv"
  record_topic /care_planner/local_planner/observation_dependency "${OUT}/observation_dependency.csv"
  if [[ "${CANDIDATE_REPLACEMENT_ENABLED:-false}" == "true" ]]; then
    record_topic /care_planner/local_planner/candidate_replacement_trigger "${OUT}/candidate_replacement_trigger.csv"
    record_topic /care_planner/local_planner/candidate_replacement_request "${OUT}/candidate_replacement_request.csv"
    record_topic /care_planner/local_planner/candidate_replacement_grant "${OUT}/candidate_replacement_grant.csv"
  fi
  record_topic /care_planner/execution/reference_state "${OUT}/low_level_reference_state.csv"
  record_topic /care_planner/execution/rate_limiter_summary "${OUT}/rate_limiter_summary.csv"
  if [ -n "${CARE_STATIC_SCENE_TRACE:-}" ]; then
    setsid python3 scripts/static_scene_monitor.py > "${LOG}/static_scene_monitor.log" 2>&1 &
    REC_PIDS+=("$!")
    REC_NAMES+=("/phase_e_record_static_scene")
  fi
  record_topic /care_arm/joint_states "${OUT}/joint_states.csv"
  record_topic /care_planner/task_trajectory "${OUT}/task_trajectory.csv"
  record_topic /care_planner/ee_target_pose "${OUT}/ee_target_pose.csv"
  record_topic /care_planner/committed_trajectory "${OUT}/committed_trajectory.csv"
  # Preserve rejected paths as well: a commit-only recorder cannot replay an
  # exact VBC rejection. Header stamps join these messages to verification_outcome.
  if [ "${RECORD_AUDITED_CANDIDATES:-false}" = "true" ]; then
    record_topic "${RAW_PLANNER_TOPIC}" "${OUT}/raw_candidate_trajectory.csv"
    record_topic /care_planner/optimized_trajectory "${OUT}/audited_candidate_trajectory.csv"
  fi
  record_topic "${TRACKER_DESIRED_TOPIC}" "${OUT}/tracker_desired_velocity.csv"
  record_topic "${ACTUATOR_TOPIC}" "${OUT}/actuator_command.csv"
  if [[ "${ACTUATOR_COMMAND_WATCHDOG}" == "true" ]]; then
    record_topic /care_arm/arm_group_velocity_controller/state "${OUT}/actuator_watchdog_state.csv"
    record_topic "${LIMITER_STAMPED_TOPIC}" "${OUT}/actuator_stamped_request.csv"
  fi
fi

# Full geometry evidence, including the original pre-retiming query.
setsid bash -lc "source '${REPO}/devel/setup.bash'; exec rosbag record --lz4 --buffsize=256 -O '${OUT}/geometry_observations.bag' /clock /care_arm/joint_states /care_planner/confidence_map/points /care_planner/perception/tof_ray_observations /tf /tf_static /care_planner/perception/tof_ray_observations/source_provenance /care_planner/final_gcdf/query_trajectory /care_planner/final_gcdf/body_sweep_anchors /care_planner/final_gcdf/constraint_batch /care_planner/optimized_trajectory /care_planner/optimized_trajectory/initial_shell_context /care_planner/committed_trajectory __name:=phase_e_record_geometry" > "${LOG}/geometry_recorder.log" 2>&1 &
REC_PIDS+=("$!")
REC_NAMES+=("/phase_e_record_geometry")

if [ -z "${CARE_BENCHMARK_ARM_TOKEN}" ]; then
echo "[WAIT] initial execution gate release (tries=${INITIAL_GATE_MAX_TRIES}, msg_timeout=${INITIAL_GATE_ECHO_TIMEOUT}s)"
if ! python3 - "${INITIAL_GATE_MAX_TRIES}" "${INITIAL_GATE_ECHO_TIMEOUT}" <<'PY'
import sys
import time

import rospy
from std_msgs.msg import String

tries = int(sys.argv[1])
msg_timeout = float(sys.argv[2])
topic = "/care_planner/execution/gate_summary"

# Keep one ROS subscriber alive for the whole wait. Repeated shell-level
# 'timeout rostopic echo' calls can expire during process startup / subscriber
# handshake even when the gate has already published released=1.
rospy.init_node(
    "careplanner_initial_gate_wait",
    anonymous=True,
    disable_signals=True,
)

last = ""
for i in range(1, tries + 1):
    try:
        msg = rospy.wait_for_message(topic, String, timeout=msg_timeout)
        last = str(msg.data)
    except rospy.ROSException:
        pass

    if "released=1" in last:
        print(f"[READY] initial execution gate released after {i} checks")
        raise SystemExit(0)

    if i % 20 == 0:
        print(f"[WAIT] gate still closed after {i} checks")
        if last:
            interesting = []
            for token in last.split():
                if token.startswith((
                    "released=", "decision=", "waypoint_ready=",
                    "release_reason="
                )):
                    interesting.append(token)
            if interesting:
                print(" ".join(interesting))
    time.sleep(0.05)

print("[ERROR] initial gate release timeout")
if last:
    print("[LAST GATE SUMMARY] " + last)
raise SystemExit(1)
PY
then
  tail -n 260 "${LOG}/controlled.log" || true
  exit 1
fi
else
  echo "[BENCHMARK] watcher and recorders arm goal first; execution gate wait is inside task window"
fi

# Start the observer before the benchmark arm. It owns no control publisher.
if [[ "${STOP_SHADOW_ENABLED}" == "true" ]]; then
  setsid "${STOP_SHADOW_PYTHON}" scripts/phase_e_stop_shadow_node.py \
    --output-dir "${OUT}/stop_shadow" --rate "${STOP_SHADOW_RATE}" \
    > "${LOG}/stop_shadow.log" 2>&1 &
  SHADOW_PID=$!
  if ! python3 - "${OUT}/stop_shadow/ready.json" "${SHADOW_PID}" <<'PYREADY'
import json,os,sys,time
from pathlib import Path
path=Path(sys.argv[1]); pid=int(sys.argv[2]); deadline=time.monotonic()+20.
while time.monotonic()<deadline:
    os.kill(pid,0)
    if path.exists():
        assert json.loads(path.read_text())['ready']
        print('[READY] read-only stop shadow has live state and snapshot service')
        break
    time.sleep(.05)
else: raise SystemExit('stop shadow readiness timeout')
PYREADY
  then
    echo "[ERROR] stop shadow startup failed; see ${LOG}/stop_shadow.log" >&2
    exit 1
  fi
fi

if [ "${USE_LOCAL_SPARSE_SCP}" = "true" ]; then
  echo "[ARCH] Sparse-SCP -> executable GCDF(${FINAL_EXECUTABLE_GCDF_ENABLED}) -> exact VBC -> single commit"
  echo "[ARCH] continuation=${COMMITTED_CONTINUATION_ENABLED} execution_audit=${EXECUTION_AUDIT_STREAM_ENABLED} probe_single_flight=${PROBE_SINGLE_FLIGHT_ENABLED}"
else
  echo "[ARCH] candidate verifier != committed execution auditor"
fi
echo "[REGIME] NORMAL -> REPAIR -> PROBE_NORMAL -> NORMAL (${PROBE_SAFE_COMMITS} safe probe commits required)"
if [ -n "${CARE_BENCHMARK_ARM_TOKEN}" ]; then
  # The existing startup deadline also covers actual receiver-side receipt.
  # Gazebo's command topic may use the stamped watchdog interface.
  rosparam set /care_planner/benchmark/actuator_readiness_required true
  rosparam set /care_planner/benchmark/qp_retry_readiness_required true
  rosparam set /care_planner/benchmark/critical_recorder_topics "['${RAW_PLANNER_TOPIC}', '${VERIFY_TOPIC}', '${VERIFY_TOPIC}/initial_shell_context', '${VERIFY_TOPIC}/protocol_status', '${COMMIT_PIPELINE_CANDIDATE_TOPIC}/admission_status', '/care_planner/verification_outcome', '${COMMITTED_TOPIC}']"
  if [ "${REGION_SCHEDULE_MODE}" = "blocker_aware_acquisition" ] && [ "${RECORDING_PROFILE}" = "full" ]; then
    rosparam set /care_planner/benchmark/observation_readiness_required true
  fi
  CARE_ACTUATOR_RECEIVER_TOPIC="${LIMITER_OUTPUT_TOPIC}"
  if [ "${ACTUATOR_COMMAND_WATCHDOG}" = "true" ]; then
    CARE_ACTUATOR_RECEIVER_TOPIC="${LIMITER_STAMPED_TOPIC}"
  fi
  rosparam set /care_planner/benchmark/actuator_readiness "{tracker_node: /trajectory_execution_manager_node, limiter_node: /joint_velocity_rate_limiter, controller_node: /gazebo, desired_topic: '${TRACKER_DESIRED_TOPIC}', command_topic: '${CARE_ACTUATOR_RECEIVER_TOPIC}', command_stamped: ${ACTUATOR_COMMAND_WATCHDOG}}"
fi
if [ "${EARLY_STOP_ON_GOAL}" = "true" ] || [ "${EARLY_STOP_ON_GOAL}" = "1" ]; then
  echo "[RUN] ${CASE_ID}: ${REGION_SCHEDULE_MODE} up to ${RUN_SECONDS}s; early stop on stable EE goal"
  python3 scripts/wait_for_phase_d_goal.py \
    --repo "${REPO}" \
    --arm-token "${CARE_BENCHMARK_ARM_TOKEN}" \
    --required-recorder "${REC_NAMES[@]}" \
    --timeout-s "${RUN_SECONDS}" \
    --position-tolerance-m "${GOAL_POSITION_TOLERANCE_M}" \
    --orientation-tolerance-rad "${GOAL_ORIENTATION_TOLERANCE_RAD}" \
    --hold-s "${GOAL_SUCCESS_HOLD_S}" \
    --settle-velocity-inf-rad-s "${GOAL_SETTLE_VELOCITY_INF_RAD_S}" \
    --settle-timeout-s "${GOAL_SETTLE_TIMEOUT_S}" \
    --post-success-record-s "${GOAL_POST_SUCCESS_RECORD_S}" \
    "${TERMINAL_OBSERVATION_ARGS[@]}" \
    --goal-position "${GX}" "${GY}" "${GZ}" \
    --goal-orientation "${GQX}" "${GQY}" "${GQZ}" "${GQW}" \
    --status-json "${OUT}/goal_stop_status.json"
else
  echo "[RUN] ${CASE_ID}: ${REGION_SCHEDULE_MODE} for fixed ${RUN_SECONDS}s ROS/Gazebo simulation time"
  python3 scripts/wait_for_ros_duration.py --duration-s "${RUN_SECONDS}"
fi


if [[ "${STOP_SHADOW_ENABLED}" == "true" ]]; then
  if ! kill -0 "${SHADOW_PID}" 2>/dev/null; then
    echo "[ERROR] stop shadow exited during the benchmark" >&2
    exit 1
  fi
  kill_group "${SHADOW_PID}"; SHADOW_PID=""
  if ! python3 - "${OUT}/stop_shadow/result.json" <<'PYRESULT'
import json,sys
from pathlib import Path
result=json.loads(Path(sys.argv[1]).read_text())
assert result['rows']>0 and result['input_hashes_unchanged']
assert result['runtime_admission'] is False and result['control_publishers']==[]
assert not any(k.startswith('observer_exception') for k in result['reason_counts'])
PYRESULT
  then
    echo "[ERROR] stop shadow evidence did not close cleanly" >&2
    exit 1
  fi
fi

kill_group "${CONTROL_PID}"; CONTROL_PID=""
kill_group "${GEN_PID}"; GEN_PID=""
kill_group "${TRACKER_PID}"; TRACKER_PID=""
# Teardown should not leave the velocity controller holding the last nonzero
# command after the tracker process exits.
if [ "${EARLY_STOP_ON_GOAL}" = "true" ] || [ "${EARLY_STOP_ON_GOAL}" = "1" ]; then
  timeout 1 rostopic pub -1 "${ACTUATOR_TOPIC}" std_msgs/Float64MultiArray \
    "data: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]" \
    >/dev/null 2>&1 || true
fi
sleep 0.2
for pid in "${REC_PIDS[@]:-}"; do kill_group "${pid}"; done
REC_PIDS=()

python3 - "${CASE_ID}" "${OUT}" "${REGION_SCHEDULE_MODE}" <<'PY'
import csv,json,math,os,re,statistics,sys
cid,out,mode=sys.argv[1:]
TOK=re.compile(r'([A-Za-z0-9_]+)=([^\s]+)')
def recs(name):
 p=os.path.join(out,name); a=[]
 if not os.path.isfile(p): return a
 with open(p,newline='',errors='replace') as f:
  rd=csv.reader(f); h=next(rd,[])
  if not h:return a
  ti=h.index('%time') if '%time' in h else 0
  di=h.index('field.data') if 'field.data' in h else 1
  for r in rd:
   if len(r)<=di:continue
   d=dict(TOK.findall(','.join(r[di:])))
   try:d['_t']=float(r[ti])/1e9
   except:d['_t']=math.nan
   if d:a.append(d)
 return a
def f(x):
 try:return float(str(x).replace('ms',''))
 except:return math.nan
reg=recs('regime_summary.csv'); cand=recs('candidate_vbc_summary.csv'); exe=recs('execution_vbc_summary.csv'); commit=recs('commit_summary.csv'); prog=recs('nominal_progress_summary.csv'); mpc=recs('mpc_summary.csv'); sched=recs('waypoint_schedule_summary.csv')
lastr=reg[-1] if reg else {}; lastc=commit[-1] if commit else {}; lastp=prog[-1] if prog else {}; lasts=sched[-1] if sched else {}
sol=[f(r.get('solve','nan')) for r in mpc]; sol=[x for x in sol if math.isfinite(x)]
repair_multi=[r for r in mpc if r.get('vbc_wp')=='multi_deadline_repair']
payload={
 'case_id':cid,
 'region_schedule_mode':mode,
 'architecture':'candidate VBC verifier != committed execution auditor; NORMAL->REPAIR->PROBE_NORMAL->NORMAL',
 'candidate_vbc_records':len(cand),
 'candidate_unsafe_records':sum(r.get('has_violation')=='1' for r in cand if r.get('trajectory_source')=='predicted'),
 'candidate_safe_records':sum(r.get('has_violation')=='0' for r in cand if r.get('trajectory_source')=='predicted'),
 'execution_vbc_records':len(exe),
 'execution_unsafe_records':sum(r.get('has_violation')=='1' for r in exe),
 'execution_safe_records':sum(r.get('has_violation')=='0' for r in exe),
 'final_regime_state':lastr.get('state') if lastr else None,
 'repair_entry_count':int(lastr.get('repair_entry_count','0')) if lastr else 0,
 'candidate_repair_entry_count':int(lastr.get('candidate_repair_entry_count','0')) if lastr else 0,
 'execution_repair_entry_count':int(lastr.get('execution_repair_entry_count','0')) if lastr else 0,
 'execution_safety_event_count':int(lastr.get('execution_safety_event_count','0')) if lastr else 0,
 'probe_entry_count':int(lastr.get('probe_entry_count','0')) if lastr else 0,
 'probe_failure_count':int(lastr.get('probe_failure_count','0')) if lastr else 0,
 'normal_entry_count':int(lastr.get('normal_entry_count','0')) if lastr else 0,
 'verification_safe_count':int(lastc.get('verification_safe_count','0')) if lastc else 0,
 'verification_unsafe_count':int(lastc.get('verification_unsafe_count','0')) if lastc else 0,
 'commit_count':int(lastc.get('commit_count','0')) if lastc else 0,
 'final_progress_phase_s':f(lastp.get('phase_s','nan')) if lastp else None,
 'final_wall_elapsed_s':f(lastp.get('wall_elapsed_s','nan')) if lastp else None,
 'mpc_solve_ms_median':statistics.median(sol) if sol else None,
 'mpc_solve_ms_max':max(sol) if sol else None,
 'multi_deadline_repair_cycles':len(repair_multi),
 'max_repair_obligation_count':max([int(r.get('repair_obligation_count','0')) for r in repair_multi] or [0]),
 'last_schedule_obligation_count':int(lasts.get('obligation_count','0')) if lasts else 0,
 'last_schedule_unreachable_at_discovery_count':int(lasts.get('unreachable_at_discovery_count','0')) if lasts else 0,
}
json.dump(payload,open(os.path.join(out,'c4_4_verified_regime_summary.json'),'w'),indent=2)
print(json.dumps(payload,indent=2))
PY

echo "[RESULT]    ${OUT}/c4_4_verified_regime_summary.json"
echo "[REGIME]    ${OUT}/regime_summary.csv"
echo "[CANDIDATE] ${OUT}/candidate_vbc_summary.csv"
echo "[EXECUTION] ${OUT}/execution_vbc_summary.csv"
echo "[EXECUTION BUNDLE] ${OUT}/execution_vbc_active_set_bundle.csv"
echo "[SCHEDULE]  ${OUT}/waypoint_schedule_summary.csv"

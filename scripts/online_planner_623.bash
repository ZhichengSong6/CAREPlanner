# Round 13 controls are set after 611 so its fixed exports cannot replace them.
care_623_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${care_623_dir}/online_planner_622.bash"
unset care_623_dir
export CARE_ROUTE_HINTS_ALL_FREE="${CARE_ROUTE_HINTS_ALL_FREE:-false}"
export CARE_ROUTE_DIAGNOSTICS="${CARE_ROUTE_DIAGNOSTICS:-false}"
export CARE_QP_CONFLICT_RECORD="${CARE_QP_CONFLICT_RECORD:-false}"
export CARE_MAP_PIPELINE_DIAGNOSTICS="${CARE_MAP_PIPELINE_DIAGNOSTICS:-false}"
export CARE_TOF_NEAR_GUARD="${CARE_TOF_NEAR_GUARD:-false}"
export CARE_REQUEST_INVARIANT_RECOVERY="${CARE_REQUEST_INVARIANT_RECOVERY:-false}"
export CARE_QP_ITER_FALLBACK="${CARE_QP_ITER_FALLBACK:-false}"
export CARE_DIAGNOSTIC_RUN="${CARE_DIAGNOSTIC_RUN:-false}"
export CARE_DIAGNOSTIC_PREARM_RAYS="${CARE_DIAGNOSTIC_PREARM_RAYS:-false}"
if [[ "$CARE_DIAGNOSTIC_PREARM_RAYS" == true && "$CARE_DIAGNOSTIC_RUN" != true ]]; then
  echo "Pre-arm ray accumulation requires CARE_DIAGNOSTIC_RUN=true" >&2
  return 2
fi
if [[ "$CARE_ROUTE_HINTS_ALL_FREE" == true && "$CARE_NO_RETURN_FREE" != true ]]; then
  echo 'All-free route hints require CARE_NO_RETURN_FREE=true' >&2
  return 2
fi
if [[ "$CARE_TOF_NEAR_GUARD" == true ]]; then
  export CARE_TOF_RENDER_NEAR=0.02
else
  export CARE_TOF_RENDER_NEAR=0.15
fi
for care_623_flag in CARE_NO_RETURN_FREE CARE_ROUTE_HINTS_ALL_FREE CARE_ROUTE_DIAGNOSTICS CARE_QP_CONFLICT_RECORD CARE_MAP_PIPELINE_DIAGNOSTICS CARE_TOF_NEAR_GUARD CARE_TOF_RENDER_NEAR CARE_REQUEST_INVARIANT_RECOVERY CARE_QP_ITER_FALLBACK CARE_DIAGNOSTIC_RUN CARE_DIAGNOSTIC_PREARM_RAYS; do
  printf '[ROUND13] %s=%s\n' "$care_623_flag" "${!care_623_flag}"
done
unset care_623_flag

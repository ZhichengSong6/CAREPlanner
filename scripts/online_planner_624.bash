# Round 14 uses the same safety and evidence contracts as Round 13.
care_624_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${care_624_dir}/online_planner_623.bash"
unset care_624_dir
export CARE_KINEMATIC_FEASIBLE_BOUNDS="${CARE_KINEMATIC_FEASIBLE_BOUNDS:-false}"
printf '[ROUND14] CARE_KINEMATIC_FEASIBLE_BOUNDS=%s\n' "$CARE_KINEMATIC_FEASIBLE_BOUNDS"

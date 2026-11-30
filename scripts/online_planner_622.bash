# Source for the Round 12 Gazebo task. Set CARE_NO_RETURN_FREE=false for S0.
care_622_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${care_622_dir}/online_planner_611.bash"
unset care_622_dir

export CARE_NO_RETURN_FREE="${CARE_NO_RETURN_FREE:-true}"
case "${CARE_NO_RETURN_FREE}" in
  true) export CARE_NO_RETURN_INTRINSICS=gazebo_square ;;
  false) export CARE_NO_RETURN_INTRINSICS=legacy ;;
  *) echo "Invalid CARE_NO_RETURN_FREE=${CARE_NO_RETURN_FREE}" >&2; return 2 ;;
esac
export CARE_NO_RETURN_FREE_MAX_DEPTH="${CARE_NO_RETURN_FREE_MAX_DEPTH:-0.75}"
printf '[NO_RETURN_FREE] launcher=%s intrinsics=%s max_axial_m=%s\n' \
  "${CARE_NO_RETURN_FREE}" "${CARE_NO_RETURN_INTRINSICS}" "${CARE_NO_RETURN_FREE_MAX_DEPTH}"

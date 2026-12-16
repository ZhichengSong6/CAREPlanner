#!/usr/bin/env bash
# Single-command launcher wrapper applying an SPD-1 runtime profile (F3ap_S_cpu.env or F3ap_S_gpu.env)
# without modifying any frozen F3a' code or parameters.
# Usage:
#   bash experiments/viscdf_spd1/launch_with_profile.sh <profile.env> <command...>
set -euo pipefail
if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <profile.env> <command...>" >&2
  exit 2
fi
PROFILE="$1"
shift
set -a
# shellcheck disable=SC1090
source "${PROFILE}"
set +a
if [[ -n "${VISCDF_TASKSET_CPUS:-}" ]]; then
  exec taskset -c "${VISCDF_TASKSET_CPUS}" "$@"
else
  exec "$@"
fi

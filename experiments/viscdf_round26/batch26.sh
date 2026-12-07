#!/usr/bin/env bash
# Serial fixed relative order only. Any failed check stops; no automatic retry.
set -euo pipefail
round26_script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
round26_workspace=$(cd -- "${round26_script_dir}/../.." && pwd)
cd -- "${round26_workspace}"
round26_first=${1:?first fixed index required}
round26_last=${2:?exclusive last fixed index required}
round26_gen_slice=${3:-60}
if [[ ! ${round26_gen_slice} =~ ^[0-9]+$ ]] || ((round26_gen_slice>600)); then
    printf '%s\n' 'Between-window GEN slice must be0..600 wall seconds' >&2
    exit 2
fi
for ((round26_index=round26_first; round26_index<round26_last; round26_index++)); do
    round26_status=0
    while true; do
        round26_status=0
        /usr/bin/python3 -u "${round26_script_dir}/admission.py" "${round26_index}" || round26_status=$?
        if [[ ${round26_status} -ne 40 ]]; then break; fi
        sleep 1
    done
    if [[ ${round26_status} -eq 20 ]]; then continue; fi
    if [[ ${round26_status} -ne 0 ]]; then exit "${round26_status}"; fi
    /usr/bin/python3 -u "${round26_script_dir}/run26.py" REP "${round26_index}"
    /usr/bin/python3 -u "${round26_script_dir}/admission.py" "${round26_index}" --after
    # GEN receives an uninterrupted calculation slice between windows. Every
    # next run26 pauses it in RAM before any Gazebo launch; actor settings and
    # the registered relative random order remain unchanged.
    sleep "${round26_gen_slice}"
done

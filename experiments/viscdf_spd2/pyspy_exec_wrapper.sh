#!/usr/bin/env bash
# External py-spy wrapper for SPD-2 D1 (records exact monotonic start timestamp before exec py-spy).
set -euo pipefail
META_PATH="$1"
CT_PATH="$2"
shift 2
python3 - "$META_PATH" <<'PY'
import json, sys, time
with open(sys.argv[1], "w") as f:
    json.dump({"t0_mono_ns": time.monotonic_ns(), "t0_wall_ns": time.time_ns()}, f)
PY
exec /home/zhicheng/.local/bin/py-spy record --nonblocking --idle --threads -r 100 -f chrometrace -o "${CT_PATH}" -- "$@"

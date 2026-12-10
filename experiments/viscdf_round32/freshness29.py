"""Record actual guard locals in RAM; flush only at process shutdown.

No file IO, clock sampling or waiting is added between the original guard's
age computation and its return. Original predicates/exceptions are retained.
"""
import atexit,json,os,time
from pathlib import Path

ROWS=[]
def capture(values,passed):
    live=values.get('live')or{}
    ROWS.append(dict(wall_ns=time.time_ns(),monotonic_ns=time.monotonic_ns(),passed=passed,
        actual_age_ns=values.get('age'),checked_physics_ns=live.get('checked_physics_ns'),
        guard_clock_ns=None if'age'not in values else live.get('checked_physics_ns',0)+values['age'],
        live_ready=live.get('ready'),threshold_ns=200_000_000,
        exact_original_guard_locals=True))

def flush():
    if not ROWS or not os.environ.get('CARE_ROUND25_WINDOW_DIR'):return
    p=Path(os.environ['CARE_ROUND25_WINDOW_DIR'])/('freshness_checks_'+str(os.getpid())+'.jsonl')
    with p.open('a')as f:
        for row in ROWS:f.write(json.dumps(row,separators=(',',':'))+'\n')
    ROWS.clear()

atexit.register(flush)

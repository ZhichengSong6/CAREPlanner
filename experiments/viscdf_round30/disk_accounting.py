from pathlib import Path
"""Read-only accounting gates and explicit watched output registration."""
import json
import time
from runtime_common import ROOT,OUT,DISK,save

def watch(tag,private):
    from pathlib import Path
    roots=[Path(private),OUT/'windows'/tag,OUT/'windows/timing'/tag,OUT/'contacts'/tag,
           OUT/'decision_audit'/tag,OUT/'paper_windows/round29',OUT/'minimum_raw29'/tag,OUT/'compression29',
           OUT/'minimum_history',OUT/'SPD',OUT/'PKG',OUT/'DEPS']
    row=dict(tag=tag,roots=[str(p) for p in roots],wall_ns=time.time_ns(),
        coverage='Entire private deployment incl output/bags/ZIPs/scratch/logs; round output/D3/D4/emitter/maps; contact/timing; defaultROS/Gazebo logs and monitor own records added by monitor')
    save(DISK/'watch_roots.json',row);return row

def reasons(row):
    errors=[];age=(time.time_ns()-row['wall_ns'])/1e9
    if not 0<=age<=4:errors.append('disk heartbeat stale or future-dated')
    if row.get('schema')!=2:errors.append('continuation2 disk accounting unavailable')
    whole=row.get('whole_scan_age_s');quick=row.get('quick_age_s')
    if whole is None or not 0<=whole+max(0,age)<=120:errors.append('whole disk scan older than120s or missing')
    if quick is None or not 0<=quick+max(0,age)<=4:errors.append('quick scan older than4s or missing')
    if row.get('pause_starts'):errors.append('disk monitoring/start pause')
    return errors

def wait_ready(timeout=120):
    deadline=time.monotonic()+timeout
    while True:
        try:
            row=json.loads((DISK/'live.json').read_text());errors=reasons(row)
            import sys
            sys.path.append(str(Path(__file__).resolve().parents[1]/'viscdf_round23'))
            from disk_watch_v2 import configuration
            if row.get('roots_generation')!=configuration()['generation']:errors.append('new watched directories not yet scanned')
        except (OSError,ValueError) as error:errors=[str(error)]
        if not errors:return row
        if time.monotonic()>deadline:raise RuntimeError('Disk accounting not ready: '+str(errors))
        time.sleep(.1)

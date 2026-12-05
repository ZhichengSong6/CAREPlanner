"""Read-only fail-closed gate. No latch/stop file can be cleared here."""
import argparse
import json
import time
from round23_common import OUT,DISK
from disk_accounting import reasons

def check(kind,first=False,rehearsal=False):
    row=json.loads((DISK/'live.json').read_text())
    errors=reasons(row)
    used=row['project_upper_bytes']
    if used is None:errors.append('no completed disk scan')
    else:
        if used+1_300_000_000+10_000_000_000>100_000_000_000: errors.append('insufficient reserve')
        if first and used>(76_000_000_000 if kind=='calibration' else 70_000_000_000):errors.append('first-start disk limit')
    if (OUT/'online_stop.json').exists():errors.append('round23 global stop retained')
    if used is not None and used>92_000_000_000:errors.append('project exceeds92GB pause threshold')
    required={'calibration':['CB'], 'F0':['CB'], 'F0L':['CB','DA'],
              'F+':['CB','DA','TB1','S1','S2','S3','S4']}[kind]
    if kind in ('F0','F0L','F+') and not rehearsal:required=required+['RH']
    for key in required:
        p=OUT/'qualification'/f'{key}.json'
        if not p.exists() or json.loads(p.read_text()).get('qualified') is not True:
            errors.append(key+' not qualified')
    return dict(allowed=not errors,kind=kind,reasons=errors,disk=row)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('kind',choices=['calibration','F0','F0L','F+']);p.add_argument('--first',action='store_true');a=p.parse_args()
    result=check(a.kind,a.first);print(json.dumps(result,indent=2));raise SystemExit(0 if result['allowed'] else 2)

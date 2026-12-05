"""Round24 launch qualification. Reading a gate never clears any stop file."""
import json,time
from round24_common import OUT,DISK,sha
from disk_accounting import reasons

def check(kind,first=False,rehearsal=False):
    row=json.loads((DISK/'live.json').read_text());errors=reasons(row);used=row.get('project_upper_bytes')
    if used is None:errors.append('no completed project scan')
    else:
        if used+4_000_000_000+10_000_000_000>100_000_000_000:errors.append('insufficient14GB start reserve')
        if first and kind!='calibration' and used>75_000_000_000:errors.append('first formal window exceeds75GB')
        if used>92_000_000_000:errors.append('above92GB pause threshold')
    if (OUT/'online_stop.json').exists():errors.append('round24 global stop retained')
    required={
        'calibration':['CB','TB2_FIT'],
        'F0':['CB'], 'F0L':['CB','DA'],
        'AV-N':['CB','DA'], 'AV-A':['CB','DA','AVA_SEMANTICS'],
        'F+M':['CB','DA','TB2_M','TB2_M_reader','TB2_M_pending21','S2','S3','S4'],
        'F+':['CB','DA','TB2_M','TB2_M_reader','TB2_M_pending21','S1','S2','S3','S4']}[kind]
    if not rehearsal and kind!='calibration':required=required+['RH_'+kind]
    for key in required:
        path=OUT/'qualification'/(key+'.json')
        if not path.exists() or json.loads(path.read_text()).get('qualified') is not True:errors.append(key+' not qualified')
    if kind in ('F+M','F+') and not errors:
        try:
            from tb2_runtime import qualified_build
            qualified_build()
        except (OSError,KeyError,ValueError,RuntimeError) as exc:errors.append('exact final build: '+str(exc))
    return dict(allowed=not errors,kind=kind,reasons=errors,disk=row)

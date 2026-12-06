"""Round25 launch qualification. Reading a gate never clears any stop file."""
import json,time
from runtime_common import OUT,DISK,sha
from disk_accounting import reasons

def check(kind,first=False,rehearsal=False):
    row=json.loads((DISK/'live.json').read_text());errors=reasons(row);used=row.get('project_upper_bytes')
    if used is None:errors.append('no completed project scan')
    else:
        if used+4_000_000_000+10_000_000_000>100_000_000_000:errors.append('insufficient14GB start reserve')
        if first and kind!='calibration' and used>75_000_000_000:errors.append('first formal window exceeds75GB')
        if used>92_000_000_000:errors.append('above92GB pause threshold')
    if (OUT/'online_stop.json').exists():errors.append('round25 global stop retained')
    if kind not in('F0L','AV-R','AV-G','AV-RG','GEN_load_only'):
        errors.append('No qualified TB3 method; brake-stack starts forbidden')
        return dict(allowed=False,kind=kind,reasons=errors,disk=row)
    required={'F0L':['CB','DA','DA_RUNTIME'],'AV-R':['CB','DA','DA_RUNTIME','AVX_SEMANTICS'],
        'AV-G':['CB','DA','DA_RUNTIME','AVX_SEMANTICS'],'AV-RG':['CB','DA','DA_RUNTIME','AVX_SEMANTICS'],
        'GEN_load_only':['GEN_C']}[kind]
    if not rehearsal and kind!='GEN_load_only':required=required+['RH_'+kind]
    for key in required:
        path=OUT/'qualification'/(key+'.json')
        if not path.exists() or json.loads(path.read_text()).get('qualified') is not True:errors.append(key+' not qualified')
    return dict(allowed=not errors,kind=kind,reasons=errors,disk=row)

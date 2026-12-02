"""Relocate a deleted historical manifest path only when its bytes are unchanged."""
from pathlib import Path
from run_round8_regression import digest,load,save

def rebind(root,path):
    data=load(path);runtime=Path(data['runtime']);changes=[]
    for group in ('entry_files','files','binaries'):
        for row in data.get(group,[]):
            if not isinstance(row,dict) or 'path' not in row or (root/row['path']).exists():continue
            marker='/baseline/fixed/runtime/'
            if not row['path'].startswith('outputs/r1_unknown_full_') or marker not in row['path']:continue
            rel=row['path'].split(marker,1)[1];candidate=runtime/rel
            if not candidate.is_file() or digest(candidate)!=row['sha256']:raise ValueError('Cannot rebind changed/missing bytes: '+row['path'])
            changes.append(dict(previous=row['path'],replacement=str(candidate.relative_to(root)),sha256=row['sha256']))
            row['path']=str(candidate.relative_to(root))
    if changes:
        data['round16_deleted_path_rebinding']=changes;save(path,data)
    return changes

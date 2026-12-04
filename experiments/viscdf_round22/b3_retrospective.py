"""Deduplicated R16/R17 frozen-acceleration retrospective, never fit B3 here."""
from collections import defaultdict
import json
from common import STUDY, OUT, sha, save
from b3_measure import one
from b3_table import check


def run():
    tablefile=OUT/'B3/brake_table_B3.json';table=json.loads(tablefile.read_text());groups=defaultdict(list)
    for root in [STUDY/'612_round16/r',STUDY/'612_round17/calibration/R']:
        for folder in root.rglob('trials'):
            for file in sorted(folder.glob('*.json')):
                row=json.loads(file.read_text());key=row.get('raw_npz_sha256')
                if not key:raise ValueError('Historical trial lacks signed raw identity: '+str(file))
                groups[key].append(file)
    rows=[]
    save(OUT/'B3/retrospective_inventory.json',dict(unique_physical_trials=len(groups),
        artifact_copies=sum(map(len,groups.values())),groups={k:[str(p) for p in v] for k,v in groups.items()},
        table_sha256=sha(tablefile)))
    for i,(identity,candidates) in enumerate(groups.items()):
        candidates=sorted(candidates,key=lambda p:('_measurement' in str(p),len(p.parts),str(p)))
        attempts=[];feature=None
        for file in candidates:
            f=one(file.parent.parent,file,historical=True)
            attempts.append(dict(path=str(file),valid=f.get('valid'),error=f.get('error')))
            if f.get('valid'):feature=f;break
        errors=[dict(kind='unresolved_historical_evidence',attempts=attempts)] if feature is None else check(table,feature)
        row=dict(raw_control_sha256=identity,passed=not errors,errors=errors,source_attempts=attempts,
                 artifact_copies=len(candidates),physical_identity=None if feature is None else feature['identity'])
        rows.append(row)
        if i%50==0:
            save(OUT/'B3/retrospective_progress.json',dict(complete=i+1,total=len(groups),covered=sum(r['passed'] for r in rows),rows=rows))
            print('B3 retrospective',i+1,'/',len(groups),'covered',sum(r['passed'] for r in rows),flush=True)
    result=dict(passed=all(r['passed'] for r in rows),trials=len(rows),covered=sum(r['passed'] for r in rows),
                table_sha256=sha(tablefile),rows=rows,used_for_fit=False,
                deduplication='Raw control SHA256; multiple measurement/reanalysis copies count once, malformed original candidates remain listed')
    save(OUT/'B3/retrospective.json',result)
    print('B3 retrospective covered',result['covered'],'/',result['trials'],'passed',result['passed'],flush=True)


if __name__=='__main__':run()

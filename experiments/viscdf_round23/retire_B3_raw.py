"""User-authorized invalid B3 raw retirement AFTER binding evidence export."""
import json
import numpy as np
from common import OLD, OUT, sha, save
from stock_compare import PHYSICS

def run():
    evidence=OUT/'B3_binding/evidence.json';receipt=OUT/'disk/B3_raw_retirement.json'
    if receipt.exists():raise RuntimeError('Retirement already recorded')
    document=json.loads(evidence.read_text())
    if len(document['rows'])<3 or document['B4_trials']!=0:raise RuntimeError('Incomplete binding evidence')
    retained=[]
    for row in document['rows']:
        if row['stock']['contacts'] or row['expiring']['contacts']:raise RuntimeError('Contact comparison requires separate review')
        trial=json.loads((OLD/'B3/validation2/trials'/('%04d.json'%row['old_trial'])).read_text())
        source=OLD/'B3/validation2/sessions'/trial['session']/'physics.bin'
        if sha(source)!=row['old_physics_sha256']:raise RuntimeError('B3 original physics hash differs')
        raw=np.memmap(source,dtype=PHYSICS,mode='r',shape=(source.stat().st_size//PHYSICS.itemsize,))
        selected=(raw['ns']>=trial['trigger_ros_ns']-50_000_000)&(raw['ns']<=row['expiring']['examined_through_ns'])
        sample=OUT/'B3_binding/comparison_raw'/('%04d.expiring.physics.bin'%row['old_trial'])
        sample.parent.mkdir(exist_ok=True);raw[selected].tofile(sample)
        retained.append(dict(path=str(sample),sha256=sha(sample),bytes=sample.stat().st_size,
            source_sha256=sha(source),original_ns_range=[int(raw['ns'][selected][0]),int(raw['ns'][selected][-1])]))
    targets=[]
    for cohort in ['fit','validation1','validation2','near_zero','near_zero2']:
        folder=OLD/'B3'/cohort
        targets+=list((folder/'trials').glob('*.npz'))
        for session in (folder/'sessions').glob('*'):
            targets += [p for p in session.glob('physics.bin') if p.is_file()]
            targets += [p for p in session.glob('*.log') if p.is_file()]
    rows=[dict(path=str(p),sha256=sha(p),bytes=p.stat().st_size,allocated_bytes=p.stat().st_blocks*512) for p in sorted(set(targets))]
    plan=dict(evidence_sha256=sha(evidence),selected_exact_physics_samples=retained,
        files=rows,logical_bytes=sum(r['bytes'] for r in rows),irreversible=True,
        retained='All trial JSON, features, controller identities/configuration, table and numerical receipts; three exact old physics clips plus every new stock comparison raw file',applied=False)
    save(OUT/'disk/B3_raw_retirement_plan.json',plan)
    from pathlib import Path
    for row in rows:Path(row['path']).unlink()
    plan['applied']=True;save(receipt,plan)
    print(json.dumps(dict(files=len(rows),logical_bytes=plan['logical_bytes'],retained_clips=len(retained))))

if __name__=='__main__':run()

"""Direct retirement of reported contact protobufs, after full CSV/category audit."""
import argparse,csv,hashlib
from pathlib import Path
from collections import Counter
from round20_protocol import stage,enabled,W
from run_round8_regression import STUDY,save,digest
from score_world_contacts import contacts_reader,packets,ns,robot_roles,pair_kind
from project_storage_budget import record

def run(root):
    enabled('CARE_ROUND20_RETIRE_REPORTED_CONTACTS');out=stage(root)/'disk';out.mkdir(exist_ok=True)
    before=record(root,label='round20_before_retirement')
    typ,schema=contacts_reader(out);roles=robot_roles((W/'src/arm_description/urdf/Arm.urdf').read_text());rows=[]
    for number in (18,19):
        for path in sorted((root/STUDY/('612_round'+str(number))/'contacts').glob('*/attempt_*/contacts.pbstream')):
            csvpath=path.with_name('contacts.csv')
            if not csvpath.exists():continue
            frames=0;mismatch=0;classes=Counter();pairs=Counter();moving=0
            with path.open('rb') as stream,csvpath.open() as audit:
                reader=csv.DictReader(audit)
                for raw in packets(stream):
                    packet=typ.FromString(raw);stamp=ns(packet.time) if packet.HasField('time') else -1
                    row=next(reader,None);frames+=1
                    if row is None or int(row['sim_ns'])!=stamp or int(row['pairs'])!=len(packet.contact):mismatch+=1
                    unique=set()
                    for c in packet.contact:
                        pair=tuple(sorted((c.collision1,c.collision2)));kind=pair_kind(*pair,roles);unique.add(kind);pairs[pair]+=1
                        if 'robot_moving' in kind or 'unclassified' in kind:moving+=1
                    classes.update(unique)
                mismatch+=sum(1 for _ in reader)
            item=dict(path=str(path.relative_to(root)),bytes=path.stat().st_size,sha256=digest(path),schema_sha256=schema,
                frames=frames,csv_mismatches=mismatch,category_frames=dict(classes),pairs=[dict(left=k[0],right=k[1],records=n) for k,n in pairs.items()],
                moving_or_unclassified=moving,CSV_preserved=str(csvpath.relative_to(root)),deleted=False,
                reason='Reported closed R18/R19 contact force protobufs unused by R20; all per-tick contact CSV and category derivatives retained; no state/command/ray/map/calibration originals targeted')
            if moving==0 and mismatch==0:
                save(path.with_name('round20_contact_retirement.json'),item);path.unlink();item['deleted']=True
            rows.append(item);save(out/'contact_retirement.json',dict(before=before,items=rows,new_archives=0,relocations=0,irreversible_unique_protobuf_retirement=True))
            print(path.parent.parent.name,'frames',frames,'moving',moving,'deleted',item['deleted'],flush=True)
    result=record(root,label='round20_after_contact_retirement');save(out/'contact_retirement_result.json',result)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);run(p.parse_args().workspace)

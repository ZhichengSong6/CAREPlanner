"""Retire closed old contact protobufs only after full-stream CSV/category audit."""
import argparse,csv,hashlib,os
from pathlib import Path
from collections import Counter
from round19_protocol import stage,KEEP,enabled,W
from run_round8_regression import STUDY,save,digest
from score_world_contacts import contacts_reader,packets,ns,robot_roles,pair_kind
from project_storage_budget import record

def run(root):
 enabled('CARE_ROUND19_RETIRE_CLOSED_CONTACTS');out=stage(root)/'disk';typ,schema=contacts_reader(out);roles=robot_roles((W/'src/arm_description/urdf/Arm.urdf').read_text());rows=[]
 for number in (16,17,18):
  for path in sorted((root/STUDY/('612_round'+str(number))/'contacts').glob('*/attempt_*/contacts.pbstream')):
   tag=path.parent.parent.name
   if tag in KEEP:continue
   csvpath=path.with_name('contacts.csv')
   if not csvpath.exists():continue
   frames=0;mismatch=0;classes=Counter();pairs=Counter();bounds={};moving=0;sha=hashlib.sha256()
   with path.open('rb') as stream,csvpath.open() as audit:
    reader=csv.DictReader(audit)
    for raw in packets(stream):
     packet=typ.FromString(raw);stamp=ns(packet.time) if packet.HasField('time') else -1;row=next(reader,None);frames+=1
     if row is None or int(row['sim_ns'])!=stamp or int(row['pairs'])!=len(packet.contact):mismatch+=1
     unique=set()
     for c in packet.contact:
      pair=tuple(sorted((c.collision1,c.collision2)));kind=pair_kind(*pair,roles);unique.add(kind);pairs[pair]+=1
      if pair not in bounds:bounds[pair]=[stamp,stamp]
      bounds[pair][1]=stamp
      if 'robot_moving' in kind or 'unclassified' in kind:moving+=1
     classes.update(unique)
    mismatch+=sum(1 for _ in reader)
   item=dict(tag=tag,path=str(path.relative_to(root)),bytes=path.stat().st_size,sha256=digest(path),schema_sha256=schema,frames=frames,csv_mismatches=mismatch,category_frames=dict(classes),moving_or_unclassified_contact_records=moving,
     collision_pairs=[dict(left=p[0],right=p[1],records=n,first_ns=bounds[p][0],last_ns=bounds[p][1]) for p,n in pairs.items()],
     parsed_csv_preserved=str(csvpath.relative_to(root)),all_online_brake_state_command_events_untouched=True,
     reason='Closed R16-R18 streams unused by R19 contact-force analysis; all packets crosschecked against retained per-tick CSV, categories and pair statistics derived first. Protected L0-L3 and all R19 streams excluded.',deleted=False)
   if moving==0 and mismatch==0:
    save(path.with_name('round19_closed_contact_audit.json'),item);path.unlink();item['deleted']=True
   rows.append(item);save(out/'closed_contact_retirement.json',dict(items=rows,deleted_bytes=sum(x['bytes'] for x in rows if x['deleted']),new_archives=0,relocations=0))
   print(tag,'closed contact audit',frames,'moving/unknown',moving,'deleted',item['deleted'],flush=True)
 record(root,label='round19_retire_closed_contact_streams')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);run(p.parse_args().workspace)

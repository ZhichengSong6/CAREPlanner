"""Seal a self-contained minimal set and round-trip verified floating snapshot deltas."""
import argparse,hashlib,json
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import numpy as np
from round18_protocol import stage
from round18_snapshots import records,blob
from run_round8_regression import load,save,digest

def run(root,tag):
 out=stage(root);dest=out/'retained'/tag;source=out/'snapshots'/tag;prefix=source/'float_map';joined=load(dest/'stage_snapshot_joins.json');used=set(joined['used_full_snapshot_hashes'])
 delta_path=dest/'full_float_deltas.zip';delta_index=[];previous=b'';previous_sha=None
 compact=Path(str(prefix)+'.minimal.json').exists()
 index=records(Path(str(prefix)+('.retained.index.jsonl' if compact else '.index.jsonl')))
 backing=str(prefix)+('.retained.lz4blocks' if compact else '.lz4blocks')
 with ZipFile(delta_path,'w',ZIP_DEFLATED,compresslevel=6) as target:
  for i,r in enumerate(index):
   sha=r['sha256']
   if sha not in used:continue
   value=blob(backing,int(r['offset']),sha)
   if len(previous)==len(value):
    payload=np.bitwise_xor(np.frombuffer(value,np.uint8),np.frombuffer(previous,np.uint8)).tobytes();kind='xor'
    check=np.bitwise_xor(np.frombuffer(payload,np.uint8),np.frombuffer(previous,np.uint8)).tobytes()
   else:payload=value;check=payload;kind='full'
   if hashlib.sha256(check).hexdigest()!=sha:raise ValueError('Float delta failed round trip')
   member='%06d.bin'%len(delta_index);target.writestr(member,payload)
   delta_index.append(dict(member=member,encoding=kind,base_sha256=previous_sha,sha256=sha,bytes=len(value)))
   previous=value;previous_sha=sha
  target.writestr('index.json',json.dumps(delta_index,separators=(',',':')))
 inventory=[]
 for p in sorted(source.iterdir()):
  if p.is_file():inventory.append(dict(path=str(p.relative_to(out)),bytes=p.stat().st_size,sha256=digest(p)))
 for p in sorted(dest.iterdir()):
  if p.is_file() and p.name not in ('manifest.json','minimal_raw_inventory.json'):inventory.append(dict(path=str(p.relative_to(out)),bytes=p.stat().st_size,sha256=digest(p)))
 manifest=load(dest/'manifest.json');manifest.update(snapshot_transaction_join_complete=joined['complete']==joined['signed'],
  signed_audit_snapshot_coverage=dict(complete=joined['complete'],signed=joined['signed']),
  minimal_raw_total_bytes=sum(r['bytes'] for r in inventory),minimal_raw_inventory='minimal_raw_inventory.json',
  full_floating_snapshot_deltas_verified=len(delta_index),raw_deleted=False,
  incomplete_required_inputs=[] if joined['complete']==joined['signed'] else ['Actual stage joins incomplete; see stage_snapshot_joins.json'])
 manifest['derived']['signed_audit_map_transaction_join']=joined['complete']==joined['signed'];save(dest/'manifest.json',manifest)
 save(dest/'minimal_raw_inventory.json',dict(tag=tag,files=inventory,total_bytes=manifest['minimal_raw_total_bytes'],
  scope='Native compressed original + compact supplement + full floating input journals + verified XOR deltas. Originals kept in their Round18 directories; no cold relocation or deletion.'))
 print(tag,manifest['minimal_raw_total_bytes'],'retained bytes',joined['complete'],'/',joined['signed'],flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);p.add_argument('tag');a=p.parse_args();run(a.workspace,a.tag)

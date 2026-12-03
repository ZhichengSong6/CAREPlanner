"""Encode every completed snapshot in place; retain all raw floating bytes."""
import argparse,json,os,hashlib,struct,zlib
from pathlib import Path
from round20_protocol import stage
from round19_snapshots import records,blob,delta_blob
from run_round8_regression import save,digest
from project_storage_budget import project_bytes

def encode(values,file):
 # Low compression level avoids spending minutes compressing unchanged zeros.
 # Container layout and decoded payloads are exactly the existing delta format.
 offsets=[];previous=b'';previous_offset=-1;previous_sha=b'\0'*32
 import numpy as np
 with Path(file).open('wb') as f:
  for i,value in enumerate(values):
   use_base=bool(i%16 and len(value)==len(previous))
   delta=np.bitwise_xor(np.frombuffer(value,np.uint8),np.frombuffer(previous,np.uint8)).tobytes() if use_base else value
   packed=zlib.compress(delta,1);offset=f.tell()
   f.write(struct.pack('<QQq32s',len(value),len(packed),previous_offset if use_base else -1,previous_sha if use_base else b'\0'*32));f.write(packed)
   offsets.append(offset);previous=value;previous_offset=offset;previous_sha=hashlib.sha256(value).digest()
 return offsets

def run(root,tag):
 out=stage(root);prefix=out/'snapshots'/tag/'float_map';receipt=Path(str(prefix)+'.delta.json')
 if receipt.exists():return
 # Caller selects completed recordings only; a changed source aborts deletion.
 reports=[];old=[];before=project_bytes(root)
 for cloud in (False,True):
  source=Path(str(prefix)+('.clouds.lz4blocks' if cloud else '.lz4blocks'))
  index=Path(str(prefix)+('.clouds.jsonl' if cloud else '.index.jsonl'))
  if not source.exists():continue
  rows=records(index);stat=source.stat();signature=digest(source)
  target=Path(str(prefix)+('.retained.clouds.dblocks' if cloud else '.retained.dblocks'))
  target_index=Path(str(prefix)+('.retained.clouds.delta.index.jsonl' if cloud else '.retained.delta.index.jsonl'))
  offsets=encode((blob(str(source),int(r['offset']),r['sha256']) for r in rows),target)
  delta_blob.cache_clear();new=[]
  for r,offset in zip(rows,offsets):
   blob(str(target),offset,r['sha256'])
   new.append(dict(r,offset=offset,previous_container_offset=r['offset']))
  now=source.stat()
  if (now.st_size,now.st_mtime_ns)!=(stat.st_size,stat.st_mtime_ns):raise RuntimeError('Source still being written; no deletion')
  target_index.write_text(''.join(json.dumps(r,separators=(',',':'))+'\n' for r in new))
  reports.append(dict(original=str(source),original_sha256=signature,original_bytes=stat.st_size,encoded=str(target),encoded_sha256=digest(target),encoded_bytes=target.stat().st_size,frames=len(rows),every_full_payload_sha256_equal=True))
  old.append(source)
 result=dict(tag=tag,files=reports,all_frames_retained=True,unread_frames_removed=0,unique_numerical_raw_deleted=False,
  encoding='XOR previous raw frame and zlib1; full keyframe every16. Every original payload SHA verified after decoding.',
  original_indices_retained=True,native_original_zip_untouched=True,location='Same numerical-map directory, no relocation',before_project_bytes=before)
 save(receipt,result)
 for source in old:source.unlink()
 result.update(after_project_bytes=project_bytes(root),bytes_released=sum(x['original_bytes']-x['encoded_bytes'] for x in reports))
 save(receipt,result);print(tag,'lossless all-frame bytes released',result['bytes_released'],flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);p.add_argument('tags',nargs='+');a=p.parse_args()
 for t in a.tags:run(a.workspace,t)

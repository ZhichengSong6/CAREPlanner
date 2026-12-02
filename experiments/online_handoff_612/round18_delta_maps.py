"""Lossless minimal-raw map encoding in place; no cold archive or control changes."""
import argparse,hashlib,json,os,struct,zlib
from pathlib import Path
import numpy as np
from round18_protocol import stage,enabled
from round18_snapshots import records,blob,delta_blob,backing,run as joins
from round18_retention_finish import run as seal
from run_round8_regression import load,save,digest

def encode(values,file,keyframe=16):
    offsets=[];previous=b'';previous_offset=-1;previous_sha=b'\0'*32
    with Path(file).open('wb') as f:
        for i,value in enumerate(values):
            use_base=bool(i%keyframe and len(value)==len(previous))
            delta=np.bitwise_xor(np.frombuffer(value,np.uint8),np.frombuffer(previous,np.uint8)).tobytes() if use_base else value
            compressed=zlib.compress(delta,6);offset=f.tell()
            f.write(struct.pack('<QQq32s',len(value),len(compressed),previous_offset if use_base else -1,previous_sha if use_base else b'\0'*32));f.write(compressed)
            offsets.append(offset);previous=value;previous_offset=offset;previous_sha=hashlib.sha256(value).digest()
    return offsets

def run(root,tag):
    enabled('CARE_ROUND18_LOSSLESS_MINIMAL_MAPS');out=stage(root);prefix=out/'snapshots'/tag/'float_map';receipt=Path(str(prefix)+'.delta.json')
    if receipt.exists():return load(receipt)
    if not Path(str(prefix)+'.minimal.json').exists():raise ValueError('Remove unread frames first, after full derivation')
    old_join=load(out/'retained'/tag/'stage_snapshot_joins.json');reports=[];old_files=[]
    for cloud in (False,True):
        data,index=backing(prefix,cloud);data=Path(data);index=Path(index)
        if not data.exists():continue
        rows=records(index);new_file=Path(str(prefix)+('.retained.clouds.dblocks' if cloud else '.retained.dblocks'));new_index=Path(str(prefix)+('.retained.clouds.delta.index.jsonl' if cloud else '.retained.delta.index.jsonl'))
        def original_values():
            for r in rows:yield blob(str(data),int(r['offset']),r['sha256'])
        offsets=encode(original_values(),new_file);new_rows=[]
        blob.cache_clear();delta_blob.cache_clear()
        for r,offset in zip(rows,offsets):
            value=blob(str(new_file),offset,r['sha256'])
            if hashlib.sha256(value).hexdigest()!=r['sha256']:raise ValueError('Non-identical raw input')
            new_rows.append(dict(r,offset=offset,previous_container_offset=r['offset']))
        with new_index.open('w') as f:
            for row in new_rows:f.write(json.dumps(row,separators=(',',':'))+'\n')
        reports.append(dict(original=str(data),original_sha256=digest(data),original_bytes=data.stat().st_size,
            encoded=str(new_file),encoded_sha256=digest(new_file),encoded_bytes=new_file.stat().st_size,frames=len(rows),every_full_payload_sha256_equal=True))
        old_files.append(data)
    proposal=dict(tag=tag,encoding='XOR with previous raw frame, zlib6; independent full keyframe every16; original full payload SHA verified at every frame',
        files=reports,unique_numerical_raw_deleted=False,native_original_zip_untouched=True,location='Same retained numerical-map directory',
        scope='Required minimal compressed raw set. Original serialization bytes round-trip exactly; no relocation and no new cold archive.')
    save(receipt,proposal)
    try:
        new_join=joins(root,tag)
        if new_join!=old_join:raise ValueError('Stage decisions or input identities changed during raw encoding')
    except Exception:
        receipt.unlink();joins(root,tag);raise
    for file in old_files:file.unlink()
    proposal.update(stage_joins_byte_equivalent=True,working_containers_directly_deleted=[str(p) for p in old_files],
        bytes_released=sum(x['original_bytes']-x['encoded_bytes'] for x in reports));save(receipt,proposal)
    seal(root,tag);print(tag,'lossless raw encoding freed',proposal['bytes_released'],'bytes',flush=True);return proposal

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);p.add_argument('tag');a=p.parse_args();run(a.workspace,a.tag)

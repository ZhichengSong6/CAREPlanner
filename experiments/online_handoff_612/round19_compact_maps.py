"""Losslessly encode ALL retained map frames in their existing directory."""
import argparse,json
from pathlib import Path
from round19_protocol import stage
from round18_delta_maps import encode
from round18_snapshots import backing,records,blob,delta_blob
from round19_snapshots import run as joins
from run_round8_regression import load,save,digest

def run(root,tag):
    out=stage(root);prefix=out/'snapshots'/tag/'float_map';receipt=Path(str(prefix)+'.delta.json')
    if receipt.exists():return load(receipt)
    before=joins(root,tag);files=[];originals=[]
    for cloud in (False,True):
        data,index=map(Path,backing(prefix,cloud))
        if not data.exists():continue
        rows=records(index);suffix='.retained.clouds' if cloud else '.retained'
        dest=Path(str(prefix)+suffix+'.dblocks');new_index=Path(str(prefix)+suffix+'.delta.index.jsonl')
        offsets=encode((blob(str(data),int(r['offset']),r['sha256']) for r in rows),dest)
        blob.cache_clear();delta_blob.cache_clear();updated=[]
        for row,offset in zip(rows,offsets):
            blob(str(dest),offset,row['sha256']) # verifies exact full serialized payload SHA
            updated.append(dict(row,offset=offset,previous_container_offset=row['offset']))
        with new_index.open('w') as stream:
            for row in updated:stream.write(json.dumps(row,separators=(',',':'))+'\n')
        files.append(dict(original=str(data),original_sha256=digest(data),original_bytes=data.stat().st_size,
                          encoded=str(dest),encoded_sha256=digest(dest),encoded_bytes=dest.stat().st_size,
                          frames=len(rows),all_frames_retained=True,every_full_payload_sha256_equal=True));originals.append(data)
    proposal=dict(tag=tag,files=files,encoding='Same-directory XOR/zlib with full keyframes every16; every original serialized input byte verified',
                  raw_frames_removed=0,unique_numerical_raw_deleted=False,native_original_zip_untouched=True,new_cold_archives=0)
    save(receipt,proposal)
    try:
        after=joins(root,tag)
        if before!=after:raise ValueError('Input identities changed after lossless encoding')
    except Exception:
        receipt.unlink();raise
    for p in originals:p.unlink()
    proposal.update(stage_joins_equivalent=True,bytes_released=sum(r['original_bytes']-r['encoded_bytes'] for r in files),old_working_containers_deleted=[str(p) for p in originals]);save(receipt,proposal)
    print(tag,'all-frame lossless in-place map encoding freed',proposal['bytes_released'],'B',flush=True);return proposal
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);p.add_argument('tags',nargs='+');a=p.parse_args()
    for tag in a.tags:run(a.workspace,tag)

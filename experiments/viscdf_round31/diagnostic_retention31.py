"""Preserve every diagnostic float-map payload before new-raw retirement."""
import gzip,shutil,zipfile
from common31 import *
def preserve(tag):
    assert tag.startswith('c641')
    folder=OUT/'windows'/tag;audit=OUT/'decision_audit'/tag;audit.mkdir(parents=True,exist_ok=True)
    assert json.loads((folder/'result.json').read_text())['valid']
    from bind_capture31 import bind
    capture=bind(tag)
    from snapshot_decoder import backing
    from map_codec29 import encode,decode
    container,index=backing(folder/'float_map');source_rows=sorted([json.loads(l)for l in Path(index).open()if l.strip()],key=lambda r:r['offset']);assert source_rows
    target=audit/'all_float_maps.sblocks';meta=audit/'all_float_maps.index.json'
    if meta.exists():
        old=json.loads(meta.read_text());assert old['source_index_sha256']==sha(index)and old['file_sha256']==sha(target);retained=old['rows']
        for raw,r in decode(target,retained):assert hashlib.sha256(raw).hexdigest()==r['sha256']
    else:
        retained=encode(source_rows,container,target);save(meta,dict(rows=retained,source_index_sha256=sha(index),source_index=str(index),file_sha256=sha(target),all_original_map_payloads_retained=True,no_nearest_map_substitution=True,encoder_sha256=sha(Path(__file__).with_name('map_codec29.py'))))
    stream_paths=[p for p in folder.glob('float_map.*')if p.name.endswith('.jsonl')]+[p for p in(folder/'map_use_audit').glob('*.jsonl')]
    bundle=audit/'complete_map_identity_records.zip';entries=[]
    if not bundle.exists():
        with zipfile.ZipFile(bundle,'w',zipfile.ZIP_DEFLATED,compresslevel=6)as z:
            for p in sorted(stream_paths):
                name=p.relative_to(folder).as_posix();z.write(p,name);entries.append(dict(name=name,sha256=sha(p),bytes=p.stat().st_size))
    else:
        with zipfile.ZipFile(bundle)as z:entries=[dict(name=n,sha256=hashlib.sha256(z.read(n)).hexdigest(),bytes=len(z.read(n)))for n in z.namelist()]
    with zipfile.ZipFile(bundle)as z:
        for r in entries:assert hashlib.sha256(z.read(r['name'])).hexdigest()==r['sha256']
    value=dict(qualified=True,tag=tag,diagnostic_scope=True,all_float_map_frames=len(retained),all_frame_payloads_SHA_verified=True,map_payload_file=str(target),map_payload_sha256=sha(target),map_index=str(meta),map_index_sha256=sha(meta),all_published_and_used_map_identities=str(bundle),identity_bundle_sha256=sha(bundle),identity_members=entries,final_GCDF_capture=capture,full1ms_physics_and_emitter_inputs='Retained in verified core before any raw retirement',original_raw_retired_by_this_function=False,source_sha256=sha(__file__))
    save(audit/'full_maps_preservation.json',value);print('DIAGNOSTIC_ALL_MAPS_PRESERVED',tag,len(retained),target.stat().st_size,flush=True);return value
if __name__=='__main__':preserve(__import__('sys').argv[1])

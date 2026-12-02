"""Exact stage-to-input joins: never substitute the nearest published map."""
import argparse,ctypes as ct,hashlib,json,struct
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from sensor_msgs.msg import PointCloud2
from round18_protocol import stage
from run_round8_regression import load,save
from slow_motion_attribution import messages

def records(file):return [json.loads(l) for l in file.open()] if file.exists() else []
def unique(rows,key):
    values={r[key] for r in rows}
    if len(values)!=1:raise ValueError('Missing or ambiguous '+key)
    return next(iter(values))

@lru_cache(maxsize=32)
def blob(file,offset,expected):
    with Path(file).open('rb') as f:
        f.seek(offset);raw,packed=struct.unpack('<QQ',f.read(16));data=f.read(packed)
    if len(data)!=packed:raise ValueError('Truncated native snapshot block')
    library=ct.CDLL('liblz4.so.1');target=ct.create_string_buffer(raw)
    size=library.LZ4_decompress_safe(data,target,len(data),raw)
    if size!=raw:raise ValueError('LZ4 snapshot length differs')
    payload=target.raw
    if hashlib.sha256(payload).hexdigest()!=expected:raise ValueError('Full floating snapshot hash differs')
    return payload

def cloud_index_hash(payload):
    msg=PointCloud2();msg.deserialize(payload)
    fields={f.name:f for f in msg.fields};n=msg.width*msg.height
    if msg.height!=1 or msg.is_bigendian:raise ValueError('Undeclared native map layout')
    content=bytearray(struct.pack('<Q',n)+np.ones(n,np.uint8).tobytes())
    for name in ('confidence','current_visibility','occupancy'):
        f=fields[name]
        if f.datatype!=7 or f.count!=1:raise ValueError('Native float map schema changed')
        values=np.ndarray((n,),dtype='<f4',buffer=msg.data,offset=f.offset,strides=(msg.point_step,))
        content.extend(struct.pack('<Q',n));content.extend(values.tobytes())
    return hashlib.sha256(content).hexdigest()

def run(root,tag):
    out=stage(root);source=out/'snapshots'/tag;prefix=source/'float_map'
    compact=Path(str(prefix)+'.minimal.json').exists()
    full_file=str(prefix)+('.retained.lz4blocks' if compact else '.lz4blocks')
    cloud_file=str(prefix)+('.retained.clouds.lz4blocks' if compact else '.clouds.lz4blocks')
    versions=defaultdict(list)
    for r in records(Path(str(prefix)+'.versions.jsonl')):versions[r['snapshot_key']].append(r)
    index={r['sha256']:r for r in records(Path(str(prefix)+('.retained.index.jsonl' if compact else '.index.jsonl')))}
    clouds=defaultdict(list)
    for r in records(Path(str(prefix)+('.retained.clouds.jsonl' if compact else '.clouds.jsonl'))):clouds[int(r['map_stamp_ns'])].append(r)
    grids=defaultdict(list)
    for r in records(Path(str(prefix)+'.tracking.jsonl')):grids[int(r['map_stamp_ns'])].append(r)
    query=defaultdict(list)
    for r in records(Path(str(prefix)+'.queries.jsonl')):query[r['request_sha256'],r['response_sha256']].append(r)
    vbc=defaultdict(list)
    for r in records(Path(str(prefix)+'.vbc_trajectory_vbc_selector_node.jsonl')):vbc[int(r['trajectory_stamp_ns'])].append(r)
    gcdf=defaultdict(list)
    for r in records(Path(str(prefix)+'.gcdf.jsonl')):
        if r['stage']=='final':gcdf[int(r['trajectory_stamp_ns'])].append(r)
    monitors=defaultdict(list)
    for r in records(Path(str(prefix)+'.monitor_inputs.jsonl')):monitors[int(r['execution_stamp_ns'])].append(r)
    dispatch=defaultdict(list)
    for r in records(Path(str(prefix)+'.dispatch.jsonl')):dispatch[str(r['session']),str(r['sequence']),r['stage']].append(r)
    refusals={}
    file=out/'retained'/tag/'native_events.jsonl'
    for event in records(file):
        if '[EXECUTION_START_REFUSED]' in event.get('text',''):
            fields=dict(x.split('=',1) for x in event['text'].split() if '=' in x)
            refusals[int(fields['execution_stamp_ns'])]=dict(fields=fields,source_event=event)
    used={};joins=[]
    def float_map(key):
        sha=unique(versions[key],'sha256');record=index[sha]
        blob(full_file,int(record['offset']),sha);used[sha]=record
        return dict(snapshot_key=key,full_float_sha256=sha)
    def grid_map(stamp,wire_hash=None):
        candidates=grids[stamp]
        if wire_hash is not None:candidates=[r for r in candidates if r['tracking_bytes_sha256']==wire_hash]
        key=unique(candidates,'snapshot_key');value=float_map(key)
        value.update(map_stamp_ns=stamp,tracking_bytes_sha256=unique(candidates,'tracking_bytes_sha256'))
        return value
    with ZipFile(out/'retained'/tag/'native_original.zip') as z:
      for at,f in messages(z,'candidate_admission_status'):
        if f.get('admission_stage')!='terminal' or f.get('committed')!='1':continue
        owner=int(f['execution_stamp_ns']);audited=int(f['audited_trajectory_stamp_ns']);row=dict(owner_ns=owner,audited_ns=audited,stages={},errors={})
        for name in ('gcdf','vbc','freshness','monitor'):
          try:
            if name=='gcdf':
                identity=unique(dispatch[str(f['session']),str(f['sequence']),'gcdf'],'audit_stamp_ns')
                entries=gcdf[int(identity)];stamp=unique(entries,'map_stamp_ns');expected=unique(entries,'decoded_float_sha256')
                cloud=clouds[int(stamp)]
                sha=unique(cloud,'sha256');record=cloud[0]
                decoded=cloud_index_hash(blob(cloud_file,int(record['offset']),sha))
                if decoded!=expected:raise ValueError('Actual GCDF decoded floating values differ')
                value=dict(map_stamp_ns=int(stamp),full_float_cloud_sha256=sha,decoded_float_sha256=decoded)
            elif name=='vbc':
                bundle=int(json.loads(f['vbc_evidence'])['bundle_seq'])
                entries=[r for r in vbc[audited] if int(r.get('next_bundle_seq',-1))==bundle]
                receipts=[q for r in entries for q in query[r['request_sha256'],r['response_sha256']]]
                key=unique(receipts,'snapshot_key');value=float_map(key)
                value.update(request_sha256=unique(entries,'request_sha256'),response_sha256=unique(entries,'response_sha256'))
            elif name=='freshness':
                value=grid_map(int(f['map_stamp_ns']))
                value['identity_source']='Actual UnifiedVerification.map_issue uses diag.map_stamp_ns from the accepted native summary; not nearest-time selection'
            else:
                entries=monitors[owner]
                if not entries:
                    if owner not in refusals:raise ValueError('No actual monitor input or explicit start refusal for signed owner')
                    value=dict(invoked=False,reason='Tracker explicitly refused this signed owner before stopSweepReason; no map was consumed',refusal=refusals[owner])
                    row['stages'][name]=value
                    continue
                values=[];seen=set()
                for r in entries:
                    identity=(int(r['map_stamp_ns']),r['tracking_bytes_sha256'])
                    if identity in seen:continue
                    seen.add(identity);values.append(grid_map(*identity))
                value=dict(actual_input_frames=len(entries),maps=values)
            row['stages'][name]=value
          except (KeyError,ValueError,IndexError) as e:row['errors'][name]=str(e)
        row['complete']=len(row['stages'])==4;joins.append(row)
    result=dict(tag=tag,signed=len(joins),complete=sum(r['complete'] for r in joins),joins=joins,
      full_floating_confidence=True,used_full_snapshot_hashes=sorted(used),
      scope='Exact audited trajectory -> actual native GCDF index floats, VBC request+response identity, actual unified freshness grid, and every actual monitor input. Full floating originals and provenance retained; no time-nearest map or uint8-only snapshot substitution.')
    save(out/'retained'/tag/'stage_snapshot_joins.json',result)
    print(tag,'full float stage joins',result['complete'],'/',len(joins),flush=True)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);p.add_argument('tag');a=p.parse_args();run(a.workspace,a.tag)

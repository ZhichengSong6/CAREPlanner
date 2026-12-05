"""Exact online map-write outcomes from passive native accepted-FREE journal.

Source acquisition and write/commit clocks remain separate. Bootstrap FREE
is never a sensor write. Missing horizons are censored rather than false.
"""
import json
import gzip,hashlib
from pathlib import Path
import numpy as np
from round24_common import save,sha
WIRE=np.dtype([('source_ns','<u8'),('write_ns','<u8'),('revision','<u8'),('cell','<u4'),('sensors','<u4')])

def load(folder):
    parts=[];receipts=[]
    root=Path(folder)/'sensor_write_audit'
    files=sorted(set(root.glob('sensor_free_*.bin'))|set(root.glob('sensor_free_*.bin.gz')))
    for physical in files:
        archived=physical.suffix=='.gz';p=physical.with_suffix('') if archived else physical
        if archived and p.exists():raise RuntimeError('Duplicate raw/archive journal')
        schema=json.loads(Path(str(p)+'.schema.json').read_text())
        if archived:
            receipt=json.loads(Path(str(physical)+'.archive.json').read_text())
            if sha(physical)!=receipt['archive_sha256']:raise RuntimeError('Sensor archive hash differs')
            with gzip.open(physical,'rb') as f:payload=f.read()
            if len(payload)!=receipt['original_bytes'] or hashlib.sha256(payload).hexdigest()!=receipt['original_sha256']:raise RuntimeError('Sensor archive decoded hash differs')
            size=len(payload);a=np.frombuffer(payload,WIRE);logical_sha=receipt['original_sha256']
        else:
            size=p.stat().st_size;a=np.fromfile(str(p),WIRE);logical_sha=sha(p)
        if schema['schema']!=2 or schema['record_bytes']!=WIRE.itemsize or size%WIRE.itemsize:raise RuntimeError('Invalid sensor write journal')
        if len(a) and (np.any(a['cell']>=33212) or np.any(a['sensors']==0) or np.any(a['sensors']>=256) or np.any(a['write_ns']<a['source_ns'])):raise RuntimeError('Invalid accepted FREE provenance')
        parts.append(a);receipts.append(dict(file=str(p),sha256=logical_sha,records=len(a)))
    if not parts:raise RuntimeError('Native sensor write logger was not enrolled')
    a=np.concatenate(parts);a=a[np.argsort(a['write_ns'],kind='stable')]
    return a,receipts

def outcomes(a,points,sensor,begin,end,complete):
    p=np.asarray(points);indices=np.rint((p-[-.95,-.95,0])/.05).astype(int)
    if p.ndim!=2 or p.shape[1]!=3 or not np.allclose(p,np.array([-.95,-.95,0])+indices*.05,atol=1e-8) or np.any(indices<0) or np.any(indices>=[38,38,23]):raise RuntimeError('Targets must be native grid centres')
    ids=np.ravel_multi_index(tuple(indices.T),(38,38,23));rows=a[(a['write_ns']>=begin)&(a['write_ns']<=end)]
    anyhit=np.isin(ids,rows['cell']);chosen=np.isin(ids,rows['cell'][(rows['sensors']&(1<<sensor))!=0]) if 0<=sensor<8 else None
    def typed(v):return [bool(x) if x or complete else None for x in v]
    return dict(any_sensor=typed(anyhit),selected_sensor=None if chosen is None else typed(chosen),complete=bool(complete),start_ns=int(begin),end_ns=int(end))

def add(folder,d4path,final_ns):
    folder=Path(folder);d4path=Path(d4path);data=json.loads(d4path.read_text());a,receipts=load(folder)
    for r in data['rows']:
        s=r['selected'];start=int(s['ros_ns']);sensor=s['selected_sensor'];p=s['points']
        r['selected_then_seen_3s']=outcomes(a,p,sensor,start,start+3_000_000_000,final_ns>=start+3_000_000_000)
        if r['arrived']:
            start=int(r['arrival_sim_ns']);end=start+1_800_000_000
            o=outcomes(a,p,sensor,start,end,final_ns>=end)
            r['O4']=o['any_sensor'];r['O4_selected_sensor']=o['selected_sensor'];r['O4_observation_complete']=o['complete'] or all(x is True for x in o['any_sensor'])
            predicted=np.asarray(r['predicted_visible'],bool);r['point_hits']=[bool(x and y) if y is not None else None for x,y in zip(predicted,r['O4'])]
            r['pose_hit']=all(r['point_hits']) if all(x is not None for x in r['point_hits']) else None
            r['O4_definition']='Accepted native sensor FREE write after occupied veto, actual write clock in arrival+[0,1.8]s; exact cell/sensor bit provenance. Bootstrap alone excluded.'
        else:
            r.update(O2=None,O3=None,O4=None,O4_selected_sensor=None,optical_status='not_arrived')
    data['all_arrivals_have_O2_O3_O4']=all(not r['arrived'] or (r.get('O2')is not None and r.get('O3')is not None and r['O4_observation_complete']) for r in data['rows'])
    data.update(sensor_write_receipts=receipts,sensor_write_records=len(a),write_clock='actual native per-cell write_ns, source_ns separately preserved',horizon_censoring='An unfinished negative horizon is null, not a failure/hit. Known positive writes can be counted before the full horizon.')
    save(d4path,data);return data

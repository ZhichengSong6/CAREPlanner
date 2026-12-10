"""Exact retained float-map times and independent native tracking-byte checks."""
import collections
import gzip
import hashlib
import json
import struct
from zipfile import ZipFile
import numpy as np
from common32 import STUDY, ROOT, sha


def load_mask22(path):
    payload=json.loads(path.read_text())
    result=set()
    for row in payload['voxels']:
        values=row['index'] if isinstance(row,dict) else row
        if len(values)!=3 or any(not isinstance(v,int) for v in values):
            raise ValueError('Invalid native mask index')
        index=tuple(values)
        if any(v<0 or v>=limit for v,limit in zip(index,(38,38,23))):
            raise ValueError('Mask index outside native lattice')
        result.add(index)
    if len(result)!=22 or len(payload['voxels'])!=22:
        raise ValueError('Mask must contain exactly22 distinct native cells')
    return result


def identities(root,tag):
    folder=root/'decision_audit'/tag
    times=collections.defaultdict(set)
    publications=collections.defaultdict(list)
    packet=folder/'published_decision_payloads.json.gz'
    if packet.exists():
        data=json.loads(gzip.decompress(packet.read_bytes()))
        for row in (data.get('map_receipt_join') or {}).get('rows',[]):
            h=row['snapshot_sha256']
            for field,label in [('snapshot_recording_sim_ns','recording'),('use_sim_ns','use')]:
                value=row.get(field)
                if value is not None:times[h].add((int(value),label))
    complete=folder/'complete_map_identity_records.zip'
    if complete.exists():
        with ZipFile(complete) as z:
            versions={}
            for name in z.namelist():
                if name.endswith('.versions.jsonl'):
                    for line in z.open(name):
                        row=json.loads(line);versions[row['snapshot_key']]=row
                        times[row['sha256']].add((int(row['ros_ns']),'recording'))
            for name in z.namelist():
                if name.endswith('.tracking.jsonl'):
                    for line in z.open(name):
                        row=json.loads(line);version=versions.get(row['snapshot_key'])
                        if version is None:continue
                        h=version['sha256']
                        publications[h].append(row)
                        times[h].add((int(row['map_stamp_ns']),'publication'))
    return times,publications


def tracking_bytes(states,version):
    """Reproduce the native PointCloud2 DATA bytes, not just a label hash.

    TrackingEvidenceGrid has38x38 columns, 32-byte IEEE metadata,23 labels,
    and an8-byte version suffix. Its published SHA hashes ALL these bytes.
    """
    state=np.asarray(states,np.uint8).reshape(38,38,23)
    output=bytearray()
    for x in range(38):
        for y in range(38):
            output.extend(struct.pack('<dddd',-.95+x*.05,-.95+y*.05,0.,.05))
            output.extend(state[x,y].tobytes())
            output.extend(struct.pack('<Q',int(version)))
    return bytes(output)


def validate_publication(raw,publication,native_state):
    states=native_state(raw,int(publication['map_stamp_ns']))
    digest=hashlib.sha256(tracking_bytes(states,publication['map_version'])).hexdigest()
    if digest!=publication['tracking_bytes_sha256']:
        raise RuntimeError('Native publication byte mismatch '+publication['snapshot_key'])
    return dict(snapshot_key=publication['snapshot_key'],
        publication_ns=int(publication['map_stamp_ns']),passed=True,
        tracking_bytes_sha256=digest,cells=33212)


def source_world(root,tag):
    from xml.etree import ElementTree as ET
    row=json.loads((root/'windows'/tag/'world_observer.json').read_text())
    from pathlib import Path
    world=Path(row['source_world'])
    if sha(world)!=row['source_world_sha256']:raise RuntimeError('Recorded world SHA mismatch')
    boxes=[]
    for model in ET.parse(world).findall('./world/model'):
        if model.findtext('static')!='true':raise RuntimeError('Unregistered dynamic scene model')
        pose=np.fromstring(model.findtext('pose','0 0 0 0 0 0'),sep=' ')
        links=model.findall('link')
        for link in links:
            local=np.fromstring(link.findtext('pose','0 0 0 0 0 0'),sep=' ')
            if np.any(abs(pose[3:])>1e-12) or np.any(abs(local[3:])>1e-12):
                raise RuntimeError('Rotated scene needs an explicit true-geometry oracle')
            for collision in link.findall('collision'):
                cp=np.fromstring(collision.findtext('pose','0 0 0 0 0 0'),sep=' ')
                size=collision.findtext('geometry/box/size')
                if size is None or np.any(abs(cp[3:])>1e-12):raise RuntimeError('Unsupported scene collision')
                boxes.append(dict(name=model.get('name')+'/'+link.get('name'),
                    center=(pose[:3]+local[:3]+cp[:3]).tolist(),
                    size=np.fromstring(size,sep=' ').tolist()))
    includes=[i.findtext('uri') for i in ET.parse(world).findall('./world/include')]
    if any(uri not in ('model://ground_plane','model://sun') for uri in includes):
        raise RuntimeError('Unregistered world include geometry')
    return dict(world=str(world),sha256=sha(world),boxes=boxes,
        ground_plane_z=0. if 'model://ground_plane' in includes else None)

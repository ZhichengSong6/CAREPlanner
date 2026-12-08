"""Shared passive scene reader. Never publishes or supplies planner inputs."""
import math
import numpy as np

def validate_world(scene):
    from pathlib import Path
    from xml.etree import ElementTree as ET
    from round26_common import sha
    result=normalize(scene);world=Path(result['world'])
    if sha(world)!=result['world_sha256']:raise ValueError('Scene world SHA differs')
    models=ET.parse(world).findall('world/model')
    if len(models)!=len(result['obstacles']):raise ValueError('Scene/world box counts differ')
    for m,b in zip(models,result['obstacles']):
        pose=np.fromstring(m.findtext('pose','0 0 0 0 0 0'),sep=' ');size=np.fromstring(m.findtext('link/collision/geometry/box/size'),sep=' ')
        if m.get('name')!=b['name']or not np.array_equal(pose[:3],b['center_m'])or not np.array_equal(size,b['size_m'])or np.any(pose[3:])or m.findtext('static')!='true':raise ValueError('Passive description differs from frozen world')
    return result

def normalize(scene):
    if 'obstacles'in scene:boxes=scene['obstacles'];kind='multi'
    elif 'box'in scene:boxes=[]if scene['box']is None else[dict(scene['box'],name='care_static_box')];kind='single'
    else:raise ValueError('Scene needs obstacles or box')
    if not isinstance(boxes,list):raise ValueError('Box list required')
    out=[]
    for i,b in enumerate(boxes):
        center=np.asarray(b['center_m'],float);size=np.asarray(b['size_m'],float)
        if center.shape!=(3,)or size.shape!=(3,)or not np.isfinite(center).all()or not np.isfinite(size).all()or np.any(size<=0):raise ValueError('Invalid box dimensions/center')
        yaw=float(b.get('yaw_rad',0.))
        if not math.isfinite(yaw)or abs(yaw)>1e-12:raise ValueError('Only registered axis-aligned boxes supported')
        out.append(dict(name=b.get('name','generated_box_%02d'%i),kind='box',center_m=center.tolist(),size_m=size.tolist(),yaw_rad=0.))
    if len({b['name']for b in out})!=len(out):raise ValueError('Duplicate box name')
    return dict(world=scene['world'],world_sha256=scene['world_sha256'],obstacles=out,source_format=kind)

def generated(world,digest,boxes):
    return normalize(dict(world=str(world),world_sha256=digest,obstacles=[dict(b,name='generated_box_%02d'%i)for i,b in enumerate(boxes)]))

def surface_mask(points,boxes,tolerance):
    p=np.asarray(points,float).reshape(-1,3);mask=np.zeros(len(p),bool);counts={}
    for b in boxes:
        d=abs(p-np.asarray(b['center_m']))-np.asarray(b['size_m'])/2
        distance=np.linalg.norm(np.maximum(d,0),axis=1)+np.minimum(np.max(d,axis=1),0)
        hit=abs(distance)<=tolerance;mask|=hit;counts[b['name']]=int(hit.sum())
    return mask,counts

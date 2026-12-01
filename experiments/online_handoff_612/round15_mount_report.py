"""Audit all 22 mount cells and report unchanged empirical r/e/s lookups."""
import argparse
from pathlib import Path
import numpy as np
from zipfile import ZipFile
from slow_motion_attribution import rows
from audit_mount_envelope import replay,RobotGeometry,distance
from run_round8_regression import STUDY,load,save
from round15_p2_stop_probe import CELLS


def audit(root):
    out=root/STUDY/'612_round15';mask=load(root/STUDY/'612_round2/fixed_mount_voxels.json')
    records=[]
    sources={p.parent.name:p for round_number in (14,15) for p in (root/STUDY/('612_round'+str(round_number))).glob('*/metrics/*/*_physical.npz')}
    for p in (root/STUDY/'612_round15').glob('*/attempts/*.json'):
        for r in load(p):
            if r.get('armed') and r.get('archive_sha256') and r.get('physics_ticks')==60001:sources.setdefault(r['tag'],None)
    for tag,source in sorted(sources.items()):
        rt=root/'.runtime_tmp'/tag/'baseline/fixed/runtime';g=RobotGeometry(rt/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf')
        if g.sha!=mask['urdf_sha256']:
            frozen=load(root/STUDY/'612_round13/frozen_mount_voxels.json')
            if g.sha!=frozen['urdf_sha256'] or sorted(x['index'] for x in frozen['voxels'])!=sorted(x['index'] for x in mask['voxels']):raise ValueError('Mask/geometry identity mismatch')
        if source is not None:q=np.load(source)['q']
        else:
            archive=next(rt.glob('*live_'+tag+'.zip'))
            with ZipFile(archive) as z:q=np.array([[float(r['field.position'+str(k)]) for k in range(7)] for r in rows(z,'joint_states')])
        poses=g.poses(['link1'],q)['link1'];items=[]
        for cell in mask['voxels']:
            xyz=np.asarray(cell['center_m']);cid=int(np.ravel_multi_index(cell['index'],replay.SHAPE));centers=[];boxes=[];lower_flange=None
            for part in g.geometry_by_link['link1']:
                T=poses@part['origin'];R=T[:,:3,:3];local=np.einsum('ni,nij->nj',xyz-T[:,:3,3],R)
                centers.append(distance(part,local));geom=part['geometry']
                if part['type']=='box':extent=np.abs(R[:,2])@(np.asarray(geom.size)/2)
                else:extent=np.abs(R[:,2,2])*geom.length/2+np.linalg.norm(R[:,2,:2],axis=1)*geom.radius
                lower=T[:,2,3]-extent-(xyz[2]+.025)-.01;boxes.append(lower)
                if part['name']=='link1_lower_flange':
                    if not np.allclose(abs(R[:,2,2]),1.):raise ValueError('Axisymmetric flange no longer upright')
                    radial=np.maximum(np.linalg.norm(np.maximum(abs(T[:,:2,3]-xyz[:2])-.025,0.),axis=1)-geom.radius,0.)
                    vertical=np.maximum(abs(T[:,2,3]-xyz[2])-geom.length/2-.025,0.)
                    lower_flange=np.hypot(radial,vertical)-.01
            ds=np.stack(centers).min(axis=0);exception=cid in CELLS
            if not exception and any(np.any(bound<lower_flange-1e-10) for part,bound in zip(g.geometry_by_link['link1'],boxes) if part['name']!='link1_lower_flange'):
                raise ValueError('Other link1 primitive could be closer to mount cube')
            items.append(dict(cell=cid,index=cell['index'],center_m=cell['center_m'],exception=exception,
                center_min_m=float(ds.min()),center_max_m=float(ds.max()),
                envelope_cube_gap_min_m=None if exception else float(lower_flange.min())))
        record=dict(tag=tag,samples=len(q),cells=items,exceptions=sum(x['exception'] for x in items),
            other_13_min_gap_m=min(x['envelope_cube_gap_min_m'] for x in items if not x['exception']),
            violations=[x for x in items if (x['exception'] and max(abs(x['center_min_m']-.0045),abs(x['center_max_m']-.0045))>1e-8) or
                (not x['exception'] and x['envelope_cube_gap_min_m']<=0)])
        records.append(record);save(out/'s6'/(tag+'.json'),record)
    table=load(Path(load(root/STUDY/'612_round10/j1/i3a/deployment.json')['approved_unified_file']))
    margins={}
    for link,row in table['links'].items():
        result=[]
        for speed in (0.,.1,.2,.3):
            if speed>row['max_calibrated_speed_mps']:result.append(dict(speed_mps=speed,supported=False));continue
            index=next(j for j,v in enumerate(table['speed_upper_mps']) if speed<=v)
            result.append(dict(speed_mps=speed,supported=True,**{k:row[k][index] for k in ('e_m','s_m','r_m')}))
        margins[link]=result
    save(out/'s6/summary.json',dict(windows=records,r_e_s=margins,table_source=load(root/STUDY/'612_round10/j1/i3a/deployment.json')['approved_unified_file'],
        evidence_scope='Each named retained Round14/Round15 measured stream; full 22-cell check, including explicit prior exceptions',
        cube_distance='Exact upright lower-flange cylinder/AABB gap minus 10mm, with other primitives excluded by vertical lower bounds'))
    print('mount reports',len(records),'violating windows',sum(bool(x['violations']) for x in records),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);audit(p.parse_args().workspace)

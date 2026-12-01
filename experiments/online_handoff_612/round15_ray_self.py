"""Recorded axial 20--150 mm body intersections and their exact free-lattice evidence."""
import argparse,ctypes as ct,subprocess,tempfile
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from audit_mount_envelope import open_bag,replay,distance
from compute_fixed_mount_mask import RobotGeometry
from ray_evidence import array,free_sample_points
from oracle_ray_model import FRAMES
from round14_prior_inputs import TAGS
from run_round8_regression import STUDY,load,save,digest


def kinematic_frames(path):
    from urdf_parser_py.urdf import URDF
    robot=URDF.from_xml_string(Path(path).read_text())
    fk=object.__new__(RobotGeometry);fk.parents={j.child:j for j in robot.joints};fk.root=robot.get_root();fk.frame='base_link';fk.joints=[j.name for j in robot.joints if j.type!='fixed']
    return fk


def kernel():
    source=Path(__file__).with_suffix('.cpp');binary=Path(tempfile.gettempdir())/('c625_ray_'+digest(source)[:20]+'.so')
    if not binary.exists():subprocess.run(['c++','-O3','-std=c++14','-shared','-fPIC',str(source),'-o',str(binary)],check=True)
    lib=ct.CDLL(str(binary));a=np.ctypeslib.ndpointer
    d=a(np.float64,flags='C_CONTIGUOUS');i=a(np.int32,flags='C_CONTIGUOUS');b=a(np.uint8,flags='C_CONTIGUOUS')
    lib.near_self_rays.argtypes=[d,i,d,ct.c_int,d,ct.c_int,b];return lib


def lattice(rays):
    points=free_sample_points(rays,all_free=True,near_guard=False)
    indices=np.floor((points-replay.LO)/replay.RES+.5).astype(int)
    indices=indices[np.all((indices>=0)&(indices<np.array(replay.SHAPE)),axis=1)]
    return np.unique(np.ravel_multi_index(indices.T,replay.SHAPE)) if len(indices) else np.empty(0,int)


def analyze(root,tags):
    from oracle_ray_model import urdf_parts
    import xml.etree.ElementTree as ET
    out=root/STUDY/'612_round15/g5';lib=kernel();reports=[]
    table=load(Path(load(root/STUDY/'612_round10/j1/i3a/deployment.json')['approved_unified_file']))
    for tag in tags:
        dest=out/(tag+'.json')
        if dest.exists() and 'raw_body_crossing_rays' in load(dest):
            record=load(dest);record['raw_scope']='Raw pixel-direction intersections before software cutoff. FREE-cell accounting uses validated mapper-input rays only.'
            save(dest,record);reports.append(record);continue
        rt=root/'.runtime_tmp'/tag/'baseline/fixed/runtime';archive=next(rt.glob('*live_'+tag+'.zip'));geom=RobotGeometry(rt/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf')
        parts=urdf_parts(ET.parse(geom.urdf_path if hasattr(geom,'urdf_path') else rt/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf').getroot(),'collision')
        # Ray frames are fixed joints present in the rendering URDF, not the collision-only one.
        fk=kinematic_frames(rt/'src/arm_description/urdf/Arm.urdf')
        if not set(FRAMES)<=set(fk.parents):raise ValueError('Collision model lacks calibrated optical frame joints')
        kinds=np.array([p[1] for p in parts],np.int32);sizes=np.ascontiguousarray([p[2] for p in parts]);offset=np.array([p[3] for p in parts]);links=[p[0] for p in parts]
        states=[];raw={};bad=np.zeros(replay.N,bool);good=bad.copy();oc=bad.copy();count=0;raw_count=0;raw_rays=0;packets=0;heads=np.zeros((8,3),np.int64);max_age=0;missing_origin=0;raw_heads=np.zeros((8,2),np.int64)
        with ZipFile(archive) as z:
            with open_bag(z.read('run/geometry_observations.bag')) as bag:
                for _,m,_ in bag.read_messages(topics=['/care_arm/joint_states']):
                    if set(fk.joints)<=set(m.name):
                        ix={n:j for j,n in enumerate(m.name)};states.append((m.header.stamp.to_nsec(),[m.position[ix[n]] for n in fk.joints]))
                ts=np.array([x[0] for x in states],np.int64);qs=np.array([x[1] for x in states]);order=np.argsort(ts);ts,qs=ts[order],qs[order]
                for topic,m,_ in bag.read_messages(topics=['/care_planner/perception/task_tof_ray_observations','/care_planner/perception/valid_interval_tof_rays']):
                    rays=array(m);stamp=m.header.stamp.to_nsec()
                    if topic.endswith('/task_tof_ray_observations'):
                        raw[stamp]=rays.copy()
                        if len(raw)>30:del raw[min(raw)]
                        for head in range(8):
                            r=rays[rays['sensor_id']==head]
                            if not len(r):continue
                            source=int(r['source_stamp_sec'][0])*10**9+int(r['source_stamp_nsec'][0]);j=int(np.searchsorted(ts,source))
                            if j<=0 or j>=len(ts):continue
                            q=qs[j-1]+(source-ts[j-1])/max(1,ts[j]-ts[j-1])*(qs[j]-qs[j-1])
                            poses=fk.poses(list(set(links)|{FRAMES[head]}),q);H=poses[FRAMES[head]][0];body=np.stack([poses[l][0] for l in links])@offset
                            origin=np.array([r['origin_'+s][0] for s in 'xyz'],float);endpoint=np.column_stack([r[s] for s in 'xyz']);v=(endpoint-origin)@H[:3,:3]
                            if np.any(v[:,2]<=0):raise ValueError('Raw ray behind calibrated optical plane')
                            pixels=np.ascontiguousarray(v[:,:2]/v[:,2,None]);R=body[:,:3,:3].transpose(0,2,1)
                            local=np.empty((len(parts),3,4));local[:,:,:3]=R@H[:3,:3];local[:,:,3]=np.einsum('nij,nj->ni',R,origin-body[:,:3,3])
                            hits=np.zeros(len(r),np.uint8);lib.near_self_rays(np.ascontiguousarray(local),kinds,sizes,len(parts),pixels,len(r),hits)
                            raw_heads[head]+=[len(r),int(hits.sum())];raw_count+=int(hits.sum());raw_rays+=len(r)
                        continue
                    labels=np.zeros(len(rays),bool);packet_raw=raw.get(stamp);packets+=1
                    for head in range(8):
                        which=np.flatnonzero(rays['sensor_id']==head)
                        if not len(which):continue
                        r=rays[which];source=int(r['source_stamp_sec'][0])*10**9+int(r['source_stamp_nsec'][0]);j=int(np.searchsorted(ts,source))
                        if j<=0 or j>=len(ts):raise ValueError('Missing bracketing measured source state')
                        max_age=max(max_age,int(max(source-ts[j-1],ts[j]-source)))
                        q=qs[j-1]+(source-ts[j-1])/max(1,ts[j]-ts[j-1])*(qs[j]-qs[j-1])
                        poses=fk.poses(list(set(links)|{FRAMES[head]}),q);H=poses[FRAMES[head]][0];body=np.stack([poses[l][0] for l in links])@offset
                        origins=packet_raw[packet_raw['sensor_id']==head] if packet_raw is not None else []
                        if len(origins):origin=np.array([origins['origin_'+s][0] for s in 'xyz'],float)
                        else:origin=H[:3,3];missing_origin+=len(which)
                        endpoint=np.column_stack([r[s] for s in 'xyz']);v=(endpoint-origin)@H[:3,:3];pixels=np.ascontiguousarray(v[:,:2]/v[:,2,None]);R=body[:,:3,:3].transpose(0,2,1)
                        local=np.empty((len(parts),3,4));local[:,:,:3]=R@H[:3,:3];local[:,:,3]=np.einsum('nij,nj->ni',R,origin-body[:,:3,3])
                        hits=np.zeros(len(which),np.uint8);lib.near_self_rays(np.ascontiguousarray(local),kinds,sizes,len(parts),pixels,len(which),hits)
                        labels[which]=hits!=0;heads[head]+=[len(which),int(hits.sum()),int((r['evidence_kind']==1).sum()) if 'evidence_kind' in r.dtype.names else 0]
                    count+=int(labels.sum());bad[lattice(rays[labels])]=True;good[lattice(rays[~labels])]=True
                    finite=rays['hit']!=0
                    if finite.any():
                        xyz=np.column_stack([rays[s][finite] for s in 'xyz']);ids=np.floor((xyz-replay.LO)/replay.RES+.5).astype(int);ids=ids[np.all((ids>=0)&(ids<np.array(replay.SHAPE)),axis=1)]
                        oc[np.ravel_multi_index(ids.T,replay.SHAPE)]=True
        only=bad&~good&~oc;used=np.zeros(replay.N,bool);physical=None
        for directory in ('612_round13/floor','612_round15/x/metrics','612_round14/c/metrics'):
            file=root/STUDY/directory/tag/(tag+'_physical.npz')
            if file.exists():physical=np.load(file);break
        if physical is not None:
            ids=np.flatnonzero(only);xyz=replay.COORDS[ids]
            for a in range(0,len(physical['q']),128):
                q=physical['q'][a:a+128];poses=geom.poses(list(table['links']),q)
                for link,row in table['links'].items():
                    ds=np.full((len(q),len(ids)),np.inf)
                    for p in geom.geometry_by_link[link]:
                        T=poses[link]@p['origin'];local=np.einsum('nvi,nij->nvj',xyz[None]-T[:,None,:3,3],T[:,:3,:3]);ds=np.minimum(ds,distance(p,local))
                    used[ids[(ds<row['r_m'][0]).any(axis=0)]]=True
        record=dict(tag=tag,validated_packets=packets,body_crossing_rays=count,only_body_crossing_free_cells=int(only.sum()),used_cells=int((only&used).sum()) if physical is not None else None,
            raw_body_crossing_rays=raw_count,raw_rays=raw_rays,raw_head_counts=raw_heads.tolist(),
            raw_scope='Raw pixel-direction intersections before software cutoff. FREE-cell accounting uses validated mapper-input rays only.',
            heads={name:dict(validated_rays=int(heads[i,0]),near_body_crossing=int(heads[i,1]),self_return_prefix=int(heads[i,2])) for i,name in enumerate(FRAMES)},
            maximum_joint_bracket_ns=max_age,raw_origin_fallback_rays=missing_origin,
            scope='Axial 0.02--0.15 m; actual validated wire coordinates and source-stamped measured interpolation; recorded packet union, not proof of historical mapper subscriber consumption. Prior evidence is separate.')
        save(dest,record);np.savez_compressed(out/(tag+'.npz'),bad=bad,good=good,only=only,occupied=oc,used=used);reports.append(record);print(record,flush=True)
    save(out/'summary.json',dict(windows=reports))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);p.add_argument('tags',nargs='+');a=p.parse_args();analyze(a.workspace,a.tags)

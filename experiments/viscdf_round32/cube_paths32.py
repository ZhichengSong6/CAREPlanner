"""Offline development certificates only; never supplies a path to a planner."""
import ctypes as ct
import json
from pathlib import Path
import numpy as np
from common32 import OUT,R31,ROOT,STUDY,TMP,save,sha,time
from cube_inputs32 import load_mask22
from cube_rejections32 import Poses
from cube_geometry32 import NativeCubes


def run():
    check=json.loads((OUT/'CUBE/CUBE4_libfcl_mesh_reference.json').read_text())
    if not check['passed']:raise RuntimeError('Distance kernel not verified')
    kernel=NativeCubes(TMP/'CUBE/cube_kernel32_libfcl.so');poses=Poses()
    if sha(kernel.library)!=check['candidate_library_sha256']:raise RuntimeError('Kernel changed')
    array=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')
    f32=np.ctypeslib.ndpointer(np.float32,flags='C_CONTIGUOUS')
    i32=np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS')
    poses.lib.d1_centers.argtypes=[array,array,ct.c_int,f32,i32]
    poses.lib.d1_displacement.argtypes=[array];poses.lib.d1_displacement.restype=ct.c_double
    scenes={s['index']:s for s in json.loads((OUT/'GEN/final_manifest.json').read_text())['scenes'] if s['split']=='development'}
    paths=json.loads((R31/'P1/search/actual_guard_development.json').read_text())['rows']
    mask=load_mask22(STUDY/'612_round11/b/phase_e_fixed_mount_voxels.json')
    idx=np.indices((38,38,23)).reshape(3,-1).T;xyz=np.array([-.95,-.95,0.])+.05*idx
    outputs=[]
    for ident in (6,19,26,39):
        scene=scenes[ident];row=next(r for r in paths if r['index']==ident)
        record=next(r for r in row['records'] if r['qualified'])
        meta=record['result'];source=Path(meta.get('path_file',Path(record['file']).with_suffix('.npz')))
        if sha(source)!=meta.get('path_sha256',meta.get('witness_sha256')):raise RuntimeError('Path SHA mismatch')
        with np.load(source) as z:q=np.ascontiguousarray(z['q'],float)
        occupied=idx[:,2]==0
        for box in scene['obstacles']:
            c=np.asarray(box['center_m']);h=np.asarray(box['size_m'])/2
            occupied|=np.all((xyz+.025>=c-h-1e-12)&(xyz-.025<=c+h+1e-12),axis=1)
        occupied&=np.array([tuple(i) not in mask for i in idx]);centers=np.ascontiguousarray(xyz[occupied])
        node=[];sphere_nodes=[];worst=None
        for knot,pose in enumerate(q):
            d=np.empty(len(centers),np.float32);owner=np.empty(len(centers),np.int32)
            if poses.lib.d1_centers(np.ascontiguousarray(pose),centers,len(centers),d,owner):raise RuntimeError(poses.lib.d1_error().decode())
            sphere=float(d.min())-.025*np.sqrt(3);sphere_nodes.append(sphere)
            # Cube contains its center and is contained in its circumsphere.
            # Any omitted center therefore cannot beat the best center SDF.
            ids=np.flatnonzero(d<=float(d.min())+.025*np.sqrt(3)+2e-6)
            values=kernel.distances(poses.shapes(pose),centers[ids]);p,c=np.unravel_index(values.argmin(),values.shape)
            minimum=float(values[p,c]);node.append(minimum)
            if worst is None or minimum<worst['cube_m']:
                worst=dict(knot=knot,cube_m=minimum,primitive=int(p),cell_xyz=centers[ids[c]].tolist())
        interval=[]
        for a,b,left,right in zip(q[:-1],q[1:],node[:-1],node[1:]):
            bound=poses.lib.d1_displacement(np.ascontiguousarray(b-a))
            interval.append(min(left,right)-bound/2)
        old=meta.get('minimum_primitive_continuous_lower_bound_m',meta.get('metric_continuous_lower_m'))
        # Removing the original over-inclusive mask cannot weaken an old lower
        # bound. Exact cube union is a subset of the old sphere union.
        lower=max(float(old),min(interval)) if interval else min(node)
        output=dict(scene=ident,path_file=str(source),path_sha256=sha(source),knots=len(q),
            old_sphere_continuous_lower_m=old,recomputed_sphere_node_min_m=min(sphere_nodes),
            cube_delta0_node_min_m=min(node),cube_delta0_continuous_lower_m=lower,
            endpoint_displacement_interval_lower_m=min(interval) if interval else min(node),
            witness=worst,native_mask22_excluded=True,
            bound_scope='Continuous primitive displacement bound plus retained sphere certificate. Node minima are separate, never called continuous corridor widths.',
            map_scope='Same omniscient50mm box voxelization and z=0 floor layer as retained certificate, with exact22 native mask.',
            delta_not_yet_applied=True,planner_input=False)
        save(OUT/'CUBE/path_comparisons'/('%02d.json'%ident),output);outputs.append(output)
        print('CUBE3_PATH',ident,'sphere_lower_mm',old*1000,'cube_node_mm',min(node)*1000,'cube_lower_mm',lower*1000,flush=True)
    save(OUT/'CUBE/CUBE3_delta0.json',dict(rows=outputs,candidate_sha256=sha(kernel.library),wall_ns=time.time_ns(),development_only=True))


if __name__=='__main__':run()

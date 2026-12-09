"""Recheck retained path certificates, without a new path-search attempt.

The immutable native50 generator certificate already proves actual-mesh
clearance from the closed occupied-box voxel union, self clearance and ground.
We verify its SHA/source/scene binding, prove the current box voxels are a
subset, and only add the checks absent from that proof: the native GCDF
primitive/sign gate and the ground's extra25mm occupied layer.

This is a certificate composition, not a looser physical predicate. The older
independent full-FCL attempt and any budget-exhausted status remain intact.
"""
import argparse,time,zipfile
from diagnostic_geometry30 import *
def run(only=None,recheck_directory=None):
    out=Path(recheck_directory)if recheck_directory is not None else OUT/'P1/D1/certificate_reuse';out.mkdir(parents=True,exist_ok=True)
    registration=out/'registration.json'
    if not registration.exists():save(registration,dict(wall_ns=time.time_ns(),source_sha256=sha(__file__),geometry_source_sha256=sha(Path(__file__).with_name('diagnostic_geometry30.py')),native50_source_sha256=sha(WORKTREE/'experiments/viscdf_round25/generate_native50.py'),no_new_RRT_or_layout_search=True,original_search_limits_not_extended=True,old_full_FCL_results_not_overwritten=True,new_checks=['exact voxel-union subset binding','same checkpoint/primitive known-occupied gate','continuous ground-layer height bound'],no_test_details_for_tuning=True,learned_scope='Explicit refined knots only; continuous physical geometry is proved separately.'))
    import gen_prior_check
    g=Geometry();m=g.mesh
    corners=[]
    from itertools import product
    for _,_,handle,_ in m.parts:
        b=np.empty(6);m.lib.scene_bounds(handle,b);corners.append(np.array(list(product(*zip(b[:3],b[3:])))))
    corners=np.asarray(corners);scenes=json.loads((R29/'GEN/final_manifest.json').read_text())['scenes'];rows=[]
    for s in sorted(scenes,key=lambda s:(s['split']!='development',s['index'])):
        if only is not None and s['index']not in only:continue
        folder=out/('development'if s['split']=='development'else'sealed_test');folder.mkdir(parents=True,exist_ok=True);p=folder/('%02d.json'%s['index'])
        if p.exists():rows.append(json.loads(p.read_text()));continue
        start=time.monotonic();source=Path(s['native50_path_file']);assert sha(source)==s['native50_path_sha256']
        assert s['native50_feasible']and s['native_voxel_width_m']==.05
        assert sha(WORKTREE/'experiments/viscdf_round25/generate_native50.py')==s['native50_certificate_source_sha256']
        assert sha(m.urdf)==s['actual_collision_URDF_sha256']
        with np.load(source)as z:path=z['q'].copy();q0=z['q0'];qgoal=z['qgoal']
        assert np.array_equal(path[0],q0)and np.array_equal(path[-1],qgoal)
        boxes=np.array([[*b['center_m'],*b['size_m']]for b in s['obstacles']],float).reshape(-1,6)
        old_voxel=gen_prior_check.voxel_boxes(boxes,.05);_,box_xyz=g.cells(boxes,ground=False)
        if len(box_xyz):
            covered=np.any(np.all((box_xyz[:,None,:]-.025>=old_voxel[None,:,:3]-old_voxel[None,:,3:]/2-1e-10)&(box_xyz[:,None,:]+.025<=old_voxel[None,:,:3]+old_voxel[None,:,3:]/2+1e-10),axis=2),axis=1)
            assert covered.all(),'Current known box voxel is outside original certified union'
        _,xyz=g.cells(boxes);cache={};witness=[];metric_lower=[];ground_lower=[];budget=[20000];failure=[]
        def check(q):
            q=np.asarray(q,float);key=q.tobytes()
            if key not in cache:
                native=g.gcdf(q,xyz);body=m.body(q);height=np.einsum('pij,pcj->pci',body[:,:3,:3],corners)+body[:,None,:3,3]
                bottom=float(height[m.owners>0,:,2].min())-1e-12
                cache[key]=(native,bottom)
            return cache[key]
        def edge(a,b,depth=0):
            ma,za=check(a);mb,zb=check(b)
            if not ma['accepted']or not mb['accepted']:
                failure.append('Retained witness fails the native occupied geometry/learned sign check');return False
            delta=np.ascontiguousarray(abs(b-a));d=g.lib.d1_displacement(delta);pad=float((m.body_levers[m.owners>0]@delta).max())
            lower=min(ma['occupied_volume_clearance_m'],mb['occupied_volume_clearance_m'])-d/2
            floor=min(za,zb)-.025-pad/2
            if delta.sum()<=.025 and lower>1e-5 and floor>0:
                metric_lower.append(lower);ground_lower.append(floor);witness.append(a.copy());return True
            if depth>=24 or budget[0]<=0:
                failure.append('Retained-certificate refinement budget exhausted; no new search');return False
            budget[0]-=1;mid=(a+b)/2
            return edge(a,mid,depth+1)and edge(mid,b,depth+1)
        valid=True
        for a,b in zip(path[:-1],path[1:]):
            if not edge(a,b):valid=False;break
        endpoint_dir=OUT/'P1/D1'/('development'if s['split']=='development'else'sealed_test')
        endpoint=json.loads((endpoint_dir/('%02d_endpoints.json'%s['index'])).read_text())
        status=endpoint['status']if endpoint['status']in('起点不合法','终点不合法')else('可行'if valid else'预算内未找到（未定）')
        r=dict(index=s['index'],case=s['case'],split=s['split'],category=s['category'],status=status,method='Composed immutable native50 continuous mesh certificate + voxel subset + new GCDF/floor checks; no new search',source_certificate_path=str(source),source_certificate_sha256=sha(source),native50_source_sha256=s['native50_certificate_source_sha256'],exact_mesh_box_and_self_certificate_reused=True,current_box_voxels_subset_proved=True,metric_node_min_m=min(v[0]['occupied_volume_clearance_m']for v in cache.values()),metric_continuous_lower_m=min(metric_lower)if metric_lower else None,floor_layer_continuous_lower_m=min(ground_lower)if ground_lower else None,learned_min=min((v[0]['learned_min']for v in cache.values()if v[0]['learned_min']is not None),default=None),evaluated_knots=len(cache),reason=None if valid else failure[-1]if failure else'No certificate',wall_s=time.monotonic()-start,original_full_FCL_attempt_preserved=True)
        if valid:
            witness.append(path[-1]);wp=p.with_suffix('.npz');np.savez_compressed(wp,q=np.asarray(witness));r['witness_sha256']=sha(wp)
        save(p,r);rows.append(r)
        if s['split']=='development':print('D1_COMPOSED_DEV',s['index'],status,round(r['wall_s'],2),flush=True)
        else:print('D1_COMPOSED_TEST_GEOMETRY_COMPLETED',flush=True)
    if only is not None:return
    assert len(rows)==39
    save(out/'development.json',dict(rows=[r for r in rows if r['split']=='development']))
    counts={}
    for r in rows:
        if r['split']=='development':continue
        counts.setdefault(r['category'],{});counts[r['category']][r['status']]=counts[r['category']].get(r['status'],0)+1
    seal=out/'test_geometry_sealed.zip'
    with zipfile.ZipFile(seal,'w',zipfile.ZIP_DEFLATED)as z:
        for p in sorted((out/'sealed_test').iterdir()):z.write(p,p.name)
    save(out/'test_counts.json',dict(counts=counts,sealed_sha256=sha(seal),no_details_released=True))
    print('D1_COMPOSED_ALL39_COMPLETE',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--only',type=int,nargs='+');p.add_argument('--recheck-directory');args=p.parse_args();run(args.only,args.recheck_directory)

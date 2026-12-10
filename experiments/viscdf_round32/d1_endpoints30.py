"""D1 stage1: developer details public; test details sealed and never printed."""
import numpy as np
from diagnostic_geometry30 import *
def run():
    out=OUT/'P1/D1';out.mkdir(parents=True,exist_ok=True)
    prereg=dict(wall_ns=time.time_ns(),source_sha256=sha(__file__),geometry_source_sha256=sha(Path(__file__).with_name('diagnostic_geometry30.py')),map_width_m=.05,map_shape=[38,38,23],primitive_inflation_m=0.,occupied_hard_margin_m=0.,near_band_m=.075,max_pairs=250,ignored_primitive_links=['base_link','link1'],mesh_fixed_mount_exempt=True,occupied_convention='Closed25mm-half-width cells intersecting solid scene boxes, plus physical ground z=0, exact22 fixed-mount mask excluded',path_search_max_iterations=2500,path_search_active_wall_budget_s=600,seed_base=2026120930,test_details_sealed=True,ROS_or_native_planner_started=False)
    p=out/'registration.json'
    if not p.exists():save(p,prereg)
    g=Geometry();scenes=json.loads((R29/'GEN/final_manifest.json').read_text())['scenes'];rows=[]
    for s in sorted(scenes,key=lambda s:(s['split']!='development',s['index'])):
        target=out/('development'if s['split']=='development'else'sealed_test')/('%02d_endpoints.json'%s['index'])
        if target.exists():rows.append(json.loads(target.read_text()));continue
        with np.load(s['native50_path_file'])as z:q0=z['q0'];qg=z['qgoal']
        boxes=np.array([[*b['center_m'],*b['size_m']]for b in s['obstacles']],float).reshape(-1,6);idx,xyz=g.cells(boxes);voxel=merged_cubes(idx)
        checks=[]
        for name,q in [('start',q0),('goal',qg)]:
            checks.append(dict(role=name,q=q.tolist(),GCDF=g.gcdf(q,xyz),exact_real=g.mesh_clearance(q,boxes),exact_voxel=g.mesh_clearance(q,voxel)))
        # No endpoint is declared invalid from a tiny serialization/rounding residue.
        invalid=[r for r in checks if r['GCDF']['occupied_volume_clearance_m']< -1e-5 or(r['GCDF']['learned_min']is not None and r['GCDF']['learned_min']< -1e-5)]
        status=('起点不合法'if invalid[0]['role']=='start'else'终点不合法')if invalid else'端点通过，路径待检查'
        r=dict(index=s['index'],case=s['case'],category=s['category'],split=s['split'],checks=checks,status=status,occupied_cells=len(xyz),occupied_cube_union_boxes=len(voxel),source_path_sha256=sha(s['native50_path_file']),native_metric_precision_note='Primitive FK/SDF uses frozen library; serialization float rounding may differ below10um. Endpoint invalidity requires >10um metric or >1e-5 signed evidence; learned output is not metres.',physical_collision_is_separate=True)
        save(target,r);rows.append(r)
        if s['split']=='development':print('D1_DEV',s['index'],status,[(x['GCDF']['occupied_volume_clearance_m'],x['GCDF']['learned_min'])for x in checks],flush=True)
        else:print('D1_TEST_GEOMETRY_COMPLETED',flush=True)
    save(out/'development_endpoints.json',dict(rows=[r for r in rows if r['split']=='development']))
    counts={}
    for r in rows:
        if r['split']=='development':continue
        k=r['category'];counts.setdefault(k,{});counts[k][r['status']]=counts[k].get(r['status'],0)+1
    save(out/'test_endpoint_counts.json',counts)
    print('D1_ENDPOINTS_COMPLETE',len(rows),flush=True)
if __name__=='__main__':run()

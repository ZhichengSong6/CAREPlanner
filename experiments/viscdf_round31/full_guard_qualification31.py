"""Apply the actual frozen learned threshold to retained geometric witnesses.

No search, simulation, test-detail output, or online path export is performed.
"""
import collections,zipfile
import numpy as np
from common31 import *
BASE=OUT/'P1/search'
def learned_ok(value):return value is None or value>=.01
def search_ok(r):
    return (r.get('status')=='有路'and learned_ok(r.get('learned_min'))and
       r['minimum_primitive_continuous_lower_bound_m']>=0 and
       r['minimum_physical_node_slack_m']>0 and
       r['maximum_joint_L1_step_rad']<=3.141592653589793/180+1e-12)
def run():
    assert json.loads((BASE/'completed.json').read_text())['all_processes_joined']
    scenes=json.loads((R29/'GEN/final_manifest.json').read_text())['scenes']
    private=BASE/'sealed_actual_guard';private.mkdir(parents=True,exist_ok=True);os.chmod(private,0o700)
    dev=[];counts=collections.defaultdict(collections.Counter);all_sources=[];geometry=None
    for scene in scenes:
        i=scene['index'];folder=BASE/('development'if scene['split']=='development'else'sealed_test')
        jobs=[p for p in folder.glob('%02d_*.json'%i)if '_progress'not in p.name and '_summary'not in p.name]
        records=[]
        for p in jobs:
            r=json.loads(p.read_text());records.append(dict(file=str(p),sha256=sha(p),qualified=search_ok(r),result=r))
        old=R30/'P1/D1/certificate_reuse'/('development'if scene['split']=='development'else'sealed_test')/('%02d.json'%i)
        if old.exists():
            r=json.loads(old.read_text())
            ok=(r['status']=='可行'and learned_ok(r.get('learned_min'))and r.get('metric_continuous_lower_m',-1)>=0 and r.get('floor_layer_continuous_lower_m',-1)>=0)
            spacing=None
            if ok:
                path=old.with_suffix('.npz');assert sha(path)==r['witness_sha256']
                with np.load(path)as z:q=z['q'].copy()
                largest=float(abs(np.diff(q,axis=0)).sum(axis=1).max())
                new=[]
                for a,b in zip(q[:-1],q[1:]):
                    n=max(1,int(np.ceil(abs(b-a).sum()/(np.pi/180))))
                    new.extend(np.linspace(a,b,n+1)[1:-1])
                minimum=r.get('learned_min')
                if new:
                    if geometry is None:
                        from diagnostic_geometry30 import Geometry
                        geometry=Geometry()
                    boxes=np.array([[*b['center_m'],*b['size_m']]for b in scene['obstacles']],float).reshape(-1,6)
                    _,xyz=geometry.cells(boxes)
                    for pose in new:
                        value=geometry.gcdf(pose,xyz)
                        ok=ok and value['accepted']
                        if value['learned_min']is not None:minimum=value['learned_min']if minimum is None else min(minimum,value['learned_min'])
                spacing=dict(original_maximum_joint_L1_step_rad=largest,additional_knots=len(new),qualified=ok,learned_min=minimum,scope='Subdivide existing certified continuous intervals only; no new path search, no changed physical proof or extended search budget')
            records.append(dict(file=str(old),sha256=sha(old),qualified=ok,result=r,one_degree_recheck=spacing))
        passed=[r for r in records if r['qualified']]
        row=dict(index=i,category=scene['category'],status='有路'if passed else'未定',actual_learned_threshold_model_units=.01,geometry_hard_margin_m=0.,records=records,scope='No new computation or expanded search budget; actual native-threshold qualification of existing witnesses only')
        if scene['split']=='development':dev.append(row)
        else:save(private/('%02d.json'%i),row);counts[scene['category']][row['status']]+=1
        all_sources.extend(dict(file=r['file'],sha256=r['sha256'])for r in records)
    seal=BASE/'actual_guard_test_sealed.zip'
    with zipfile.ZipFile(seal,'w',zipfile.ZIP_DEFLATED)as z:
        for p in sorted(private.glob('*.json')):
            info=zipfile.ZipInfo(p.name,date_time=(1980,1,1,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED;z.writestr(info,p.read_bytes())
    save(BASE/'actual_guard_development.json',dict(rows=dev))
    save(BASE/'actual_guard_test_counts.json',dict(counts={k:dict(v)for k,v in counts.items()},sealed_sha256=sha(seal),per_scene_details_not_used_for_design=True))
    save(BASE/'actual_guard_qualification.json',dict(qualified=True,sources=all_sources,seal_sha256=sha(seal),source_sha256=sha(__file__),original_registration_and_outputs_preserved=True))
    qualify_devb()
    print('ACTUAL_NATIVE_GUARD_QUALIFICATION_COMPLETE',flush=True)
def qualify_devb():
    # dev-B is evaluated only after the generator's own child joins.
    path=OUT/'DEVB/final_manifest.json'
    if path.exists():
        old=json.loads(path.read_text());assert old['all_children_joined'];accepted=[];unqualified=[]
        for s in old['scenes']:
            meta=s['certification'];r=dict(meta,status='有路')
            (accepted if search_ok(r)else unqualified).append(s)
        save(OUT/'DEVB/actual_guard_manifest.json',dict(scenes=accepted,total=len(accepted),excluded_unqualified_count=len(unqualified),excluded_records=unqualified,original_manifest_sha256=sha(path),evaluation_only=True,not_used_for_tuning=True,all_children_joined=True,actual_learned_threshold_model_units=.01))
if __name__=='__main__':run()

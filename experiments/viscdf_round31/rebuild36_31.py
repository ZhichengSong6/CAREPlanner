"""Recompute legacy36 tables into a new writer tree; leave originals untouched."""
import subprocess,sys,zipfile
from common31 import *
HERE=Path(__file__).resolve().parent
DEST=OUT/'PKG/recomputed_legacy36'
# Original functions execute with their original reader namespace. Only their
# save function is redirected, preserving input provenance and table bytes.
DERIVE=r'''
import importlib,sys
from pathlib import Path
import common30
root=Path(sys.argv[1]);save=common30.save
for name in ['d2_records30','d3_d4_30','d5_etp30']:
 m=importlib.import_module(name)
 def redirected(path,value):
  p=Path(path);save(root/p.relative_to(common30.OUT),value)
 m.save=redirected;m.run()
'''
def run():
    scratch();DEST.mkdir(parents=True,exist_ok=True);ref=json.loads((R30/'PKG/v3/manifest.json').read_text());assert len(ref['outputs'])==36
    for r in ref['inputs']+ref['outputs']:
        p=Path(r['file']);p=p if p.is_absolute()else WORKTREE/p
        assert sha(p)==r['sha256'],str(p)
    from recheck_v2_30 import run as v2
    v2()
    env=dict(os.environ,PYTHONPATH=':'.join([str(WORKTREE/'experiments/viscdf_round30'),str(WORKTREE/'experiments/viscdf_round29'),str(WORKTREE/'experiments/viscdf_round24'),str(WORKTREE/'experiments/viscdf_round23'),'/opt/ros/noetic/lib/python3/dist-packages',str(ROOT/'devel/lib/python3/dist-packages')]),MKL_NUM_THREADS='2',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',LD_LIBRARY_PATH=str(ROOT/'devel/lib')+':/opt/ros/noetic/lib:/opt/ros/noetic/lib/x86_64-linux-gnu',TMPDIR=str(TMP),TMP=str(TMP),TEMP=str(TMP))
    subprocess.run(['/usr/bin/python3','-u','-c',DERIVE,str(DEST)],cwd=WORKTREE,env=env,check=True)
    numeric=DEST/'certificate_check';subprocess.run(['/home/zhicheng/miniconda3/envs/ncdf_l4c/bin/python','-u',str(WORKTREE/'experiments/viscdf_round30/d1_reuse30.py'),'--recheck-directory',str(numeric)],cwd=WORKTREE,env=env,check=True)
    d1=R30/'P1/D1/certificate_reuse';keys=('index','case','split','category','status','source_certificate_sha256','native50_source_sha256','metric_node_min_m','metric_continuous_lower_m','floor_layer_continuous_lower_m','learned_min','evaluated_knots','reason');verified=[]
    for parent in('development','sealed_test'):
        for p in sorted((d1/parent).glob('*.json')):
            a=json.loads(p.read_text());b=json.loads((numeric/parent/p.name).read_text());assert all(a[k]==b[k]for k in keys),'Retained physical certificate numeric recheck differs';verified.append(parent)
    assert len(verified)==39
    results=[]
    for r in ref['outputs']:
        name=r['name']
        if name.startswith('v2/'):
            value=json.loads((OUT/'DK/paper_recheck/PKG/v2'/(name[3:]+'.json')).read_text())
        elif name in('D2','D3','D4','D5'):value=json.loads((DEST/'P1'/name/'summary.json').read_text())
        elif name=='D1_certificate_recompute':value=dict(total=39,all_scientific_fields_equal=True,scope='Exact re-evaluation of retained witnesses and certificate-composition checks; no new path search; no per-test details released.')
        elif name=='D1_development':
            rows=[]
            for p in sorted((d1/'development').glob('*.json')):
                v=json.loads(p.read_text());v['endpoints']=json.loads((R30/'P1/D1/development'/(p.stem+'_endpoints.json')).read_text())['checks'];rows.append(v)
            value=dict(rows=rows,geometry_certificate_rechecked=True,continuous_learned_sign_not_claimed=True,unresolved_does_not_prove_infeasibility=True)
        elif name=='D1_independent_fullFCL_attempts':value=dict(rows=[json.loads(p.read_text())for p in sorted((R30/'P1/D1/development').glob('*_path.json'))],terminated_checkpoint=json.loads((R30/'DR/D1_independent_attempt_checkpoint.json').read_text()),original_results_not_overwritten=True)
        elif name=='D1_test_category_counts':
            seal=d1/'test_geometry_sealed.zip';counts={}
            with zipfile.ZipFile(seal)as z:
                for n in z.namelist():
                    if n.endswith('.json'):
                        v=json.loads(z.read(n));counts.setdefault(v['category'],{});counts[v['category']][v['status']]=counts[v['category']].get(v['status'],0)+1
            value=dict(counts=counts,sealed_sha256=sha(seal),per_scene_details_not_released=True)
        else:
            path={'cleanup':R30/'DK/cleanup_closed.json','P0_stop':R30/'P0/line_stop.json','offline_regressions':R30/'checks/offline_regressions.json','amendment_draft':R30/'P7/test_amendment_draft.json'}.get(name)
            if path is None:
                assert name=='completion';path=Path(r['file']) # immutable historical completion/measurement metadata
            value=json.loads(path.read_text())
        target=DEST/'tables'/(name+'.json');save(target,value);actual=sha(target);assert actual==r['sha256'],'Original36 table mismatch '+name;results.append(dict(name=name,file=str(target),sha256=actual,original_sha256=r['sha256'],equal=True))
    save(DEST/'manifest.json',dict(qualified=True,old36_recomputed=True,rows=results,original_manifest_sha256=sha(R30/'PKG/v3/manifest.json'),old_original_files_unchanged=True,scope='23v2 numeric tables via original redirected entrypoint; D2-D5 rederived from native core evidence; all39 retained geometry certificates reevaluated; original measurement/administrative metadata retained as inputs.',source_sha256=sha(__file__)))
    print('LEGACY36_RECOMPUTE_PASS',len(results),flush=True)
if __name__=='__main__':run()

"""One-command Round30 v3 table rebuild; missing online work stays missing.

The original v2 algorithms are executed again with redirected writers. D2-D5
are re-derived from retained native records/physics. D1 geometry measurement
and path-certificate records are retained experimental inputs: aggregation is
recomputed, search/timing is not repeated. Test details stay in their seal.
"""
import collections,shutil,subprocess,sys,zipfile
from common30 import *
def run():
    stop=json.loads((OUT/'P0/line_stop.json').read_text());assert stop['offline_diagnosis_and_P7_only']and stop['all_further_launches_stopped']
    folder=OUT/'PKG/v3';folder.mkdir(parents=True,exist_ok=True);inputs={};tables=[]
    def source(p):
        p=Path(p);inputs[str(p)]=dict(file=str(p),sha256=sha(p));return p
    def table(name,value):
        p=folder/(name+'.json');save(p,value);tables.append(dict(name=name,file=str(p),sha256=sha(p)))
    from recheck_v2_30 import run as rebuild_base
    rebuild_base()
    old=json.loads(source(R29/'PKG/v2/manifest.json').read_text())
    for r in old['inputs']:
        if sha(source(r['file']))!=r['sha256']:raise RuntimeError('Protected original v2 input changed')
    for r in old['outputs']:
        p=OUT/'DK/paper_recheck/PKG/v2'/(r['name']+'.json')
        if sha(source(p))!=r['sha256']:raise RuntimeError('Original-v2 recomputation changed')
        table('v2/'+r['name'],json.loads(p.read_text()))
    for script in('d2_records30.py','d3_d4_30.py','d5_etp30.py'):
        p=Path(__file__).with_name(script);source(p);subprocess.run([sys.executable,str(p)],cwd=WORKTREE,check=True)
    # Fresh numeric certificate verification in an isolated writer namespace.
    recheck=folder/'D1_certificate_recheck'/str(time.time_ns());env=dict(os.environ,MKL_NUM_THREADS='2',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',TMPDIR=str(TMP),LD_LIBRARY_PATH=str(ROOT/'devel/lib')+':/opt/ros/noetic/lib:/opt/ros/noetic/lib/x86_64-linux-gnu')
    subprocess.run(['/home/zhicheng/miniconda3/envs/ncdf_l4c/bin/python',str(Path(__file__).with_name('d1_reuse30.py')),'--recheck-directory',str(recheck)],cwd=WORKTREE,env=env,check=True)
    d1=OUT/'P1/D1/certificate_reuse';numeric_keys=('index','case','split','category','status','source_certificate_sha256','native50_source_sha256','metric_node_min_m','metric_continuous_lower_m','floor_layer_continuous_lower_m','learned_min','evaluated_knots','reason')
    verified=[]
    for p in sorted(d1.glob('*/*.json')):
        if p.parent.name not in('development','sealed_test'):continue
        a=json.loads(p.read_text());b=json.loads((recheck/p.relative_to(d1)).read_text())
        if any(a[k]!=b[k]for k in numeric_keys):raise RuntimeError('D1 certificate recomputation differs')
        verified.append(dict(split=a['split'],scientific_fields_equal=True))
    assert len(verified)==39
    table('D1_certificate_recompute',dict(total=39,all_scientific_fields_equal=True,scope='Exact re-evaluation of retained witnesses and certificate-composition checks; no new path search; no per-test details released.'))
    dev=[]
    for p in sorted((d1/'development').glob('*.json')):
        r=json.loads(source(p).read_text());endpoint=OUT/'P1/D1/development'/(p.stem+'_endpoints.json');r['endpoints']=json.loads(source(endpoint).read_text())['checks'];dev.append(r)
        witness=p.with_suffix('.npz')
        if witness.exists():source(witness)
        source(r['source_certificate_path']);source(Path(r['source_certificate_path']).parent/'result.json')
    if len(dev)!=10:raise RuntimeError('D1 development geometry incomplete')
    table('D1_development',dict(rows=dev,geometry_certificate_rechecked=True,continuous_learned_sign_not_claimed=True,unresolved_does_not_prove_infeasibility=True))
    old_attempts=[json.loads(source(p).read_text())for p in sorted((OUT/'P1/D1/development').glob('*_path.json'))]
    table('D1_independent_fullFCL_attempts',dict(rows=old_attempts,terminated_checkpoint=json.loads(source(OUT/'DR/D1_independent_attempt_checkpoint.json').read_text()),original_results_not_overwritten=True))
    seal=source(d1/'test_geometry_sealed.zip');counts={}
    with zipfile.ZipFile(seal)as z:
        for n in z.namelist():
            if not n.endswith('.json'):continue
            r=json.loads(z.read(n));counts.setdefault(r['category'],{});counts[r['category']][r['status']]=counts[r['category']].get(r['status'],0)+1
    if sum(sum(v.values())for v in counts.values())!=29:raise RuntimeError('D1 test geometry count incomplete')
    table('D1_test_category_counts',dict(counts=counts,sealed_sha256=sha(seal),per_scene_details_not_released=True))
    for part in('D2','D3','D4','D5'):
        p=source(OUT/'P1'/part/'summary.json');table(part,json.loads(p.read_text()))
    for p in sorted((OUT/'P1/D2').glob('c639*.json')):source(p)
    for p in sorted((OUT/'P1/D5').glob('c639*.json')):source(p)
    for p in sorted((R29/'paper_windows/round29').glob('*.zip')):source(p)
    source(STUDY/'viscdf_round26/paper_windows/round26/c636fl015n2.zip')
    scene_manifest=source(R29/'GEN/final_manifest.json')
    for s in json.loads(scene_manifest.read_text())['scenes']:
        source(s['native50_path_file']);source(Path(s['native50_path_file']).parent/'result.json')
    frozen=ROOT/'.runtime_tmp/viscdf_round25/AVX_final/tree'
    import xml.etree.ElementTree as ET
    for name in('Arm.urdf','Arm_with_self_filter_collision.urdf'):
        urdf=source(frozen/'src/arm_description/urdf'/name)
        for mesh in ET.parse(urdf).getroot().findall('.//collision/geometry/mesh'):
            filename=mesh.get('filename');prefix='package://arm_description/';assert filename.startswith(prefix)
            source(frozen/'src/arm_description'/filename[len(prefix):])
    for p in (ROOT/'.runtime_tmp/viscdf_round30/D1/d1_geometry.so',ROOT/'.runtime_tmp/c629_build/frozen_recovered/libtrajectory_risk_evaluator.so',ROOT/'.runtime_tmp/c639g06023e1/baseline/fixed/runtime/src/care_collision_cdf/checkpoints/cdf_25mm_v2/model.pt',WORKTREE/'experiments/viscdf_round24/generate_scenes.py',WORKTREE/'experiments/viscdf_round24/scene_geometry.cpp',WORKTREE/'experiments/viscdf_round25/generate_native50.py',Path(__file__).with_name('gen_prior_check.py'),Path(__file__).with_name('a1_oracle.py'),Path(__file__).with_name('a1_mesh.cpp'),OUT/'DR/D1_certificate_composition_scope.json',OUT/'checks/native_String_JSON_roundtrip.json'):source(p)
    for name,p in [('cleanup',OUT/'DK/cleanup_closed.json'),('P0_stop',OUT/'P0/line_stop.json'),('offline_regressions',OUT/'checks/offline_regressions.json'),('amendment_draft',OUT/'P7/test_amendment_draft.json')]:table(name,json.loads(source(p).read_text()))
    # Stage status is evidence of the P0 stop, not synthetic F1 metrics.
    missing=['P0 live16 selfchecks/static/prelaunch rehearsal not executed after audit-entrypoint failure','D1 retained-witness checks:3 developer and10 test geometries unresolved; no illegal endpoint proved and no scene excluded; independent fullFCL attempt preserved, no extra search budget used','Exact per-rejected audited executable/final GCDF batches missing:1325 occupied/mixed identities unresolved;1 UNKNOWN VBC rejection directly classified','F0L-diag/P2 windows not permitted under P0 stop','F1/F1prime builds and validation not done','Rebuilt controls, AV-O3 and EtP1 not done','dev-B not generated under P0 stop; shared-start/pair interpretation pending','F1 full-decision timing unavailable','No test windows; amendment is not effective','Resident monitor daemon interruption109.583s violates heartbeat4s requirement']
    table('completion',dict(branch='P0 stopped: offline diagnosis and P7 only',formal=0,nonformal=0,new_online_results=False,missing=missing))
    for p in sorted(Path(__file__).parent.glob('*30.py')):source(p)
    source(Path(__file__).with_name('d1_geometry30.cpp'))
    for p in (OUT/'P1/D1/registration.json',OUT/'P1/D1/path_scope.json',OUT/'P1/D1/geometry_build.json',d1/'registration.json',OUT/'P1/D5/registration.json',OUT/'DA/runtime_review.json',OUT/'DR/disk_cleanup_target.json',OUT/'DR/P0_line_stop_scope.json',OUT/'DR/daemon_recovery.json',OUT/'DR/D5_record_enrichment.json',OUT/'DR/D5_preregistered_source.py',OUT/'DR/D1_composition_preregistered_source.py',OUT/'DR/D1_composition_IO_fix.json'):source(p)
    manifest=dict(version='v3',one_command='python3 experiments/viscdf_round30/package30.py',tables_recomputed=True,original_v2_table_SHA_matches=23,D1_scope='Retained physical certificates composed with freshly re-evaluated GCDF/floor checks; all39 scientific records equal. No search rerun and no continuous learned-sign claim.',D2_D5_scope='Re-derived from immutable historical native core/physics records; unresolved stays explicit.',inputs=list(inputs.values()),outputs=tables,missing=missing,source_sha256=sha(__file__),wall_ns=time.time_ns(),P0_stop_unchanged=True,no_test_run=True)
    save(folder/'manifest.json',manifest);print('PAPER_V3',len(tables),'tables',len(inputs),'inputs',sha(folder/'manifest.json'),flush=True)
if __name__=='__main__':run()

"""Serial scene batches, four preregistered method/seed workers per scene."""
import concurrent.futures,subprocess,sys,zipfile
from common31 import *
from host_control import process,gz_processes
PYTHON='/home/zhicheng/miniconda3/envs/ncdf_l4c/bin/python'
HERE=Path(__file__).resolve().parent
BASE=OUT/'P1/search'
def run():
    assert not gz_processes(),'Offline computation must not overlap Gazebo'
    config=json.loads((BASE/'registration.json').read_text());assert sha(HERE/'paths31.py')in(config['source_sha256'],json.loads((BASE/'implementation_erratum.json').read_text())['corrected_source_sha256'])
    old=R30/'P1/D1/certificate_reuse/sealed_test'
    unresolved=[json.loads(p.read_text())['index']for p in old.glob('*.json')if json.loads(p.read_text())['status']!='可行'];assert len(unresolved)==10
    private=BASE/'sealed_test';private.mkdir(parents=True,exist_ok=True);os.chmod(private,0o700)
    # Keep per-test work-list private; emit only aggregate progress.
    save(private/'search_identity.json',dict(indices=sorted(unresolved),source_sha256=sha(__file__),config_sha256=sha(BASE/'registration.json')))
    scenes=json.loads((R29/'GEN/final_manifest.json').read_text())['scenes'];counts={};results=[]
    env=dict(os.environ,MKL_NUM_THREADS='2',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',LD_LIBRARY_PATH=str(ROOT/'devel/lib')+':/opt/ros/noetic/lib:/opt/ros/noetic/lib/x86_64-linux-gnu',TMPDIR=str(TMP),TMP=str(TMP),TEMP=str(TMP))
    for position,index in enumerate([19,26,39]+sorted(unresolved)):
        s=next(s for s in scenes if s['index']==index);folder=BASE/('development'if s['split']=='development'else'sealed_test')
        def child(task):
            method,seed=task;stem='%02d_%s_s%d'%(index,method,seed);target=folder/(stem+'.json')
            if target.exists():return json.loads(target.read_text())
            log=folder/(stem+'.log');log.parent.mkdir(parents=True,exist_ok=True)
            with log.open('w')as stream:
                p=subprocess.Popen([PYTHON,'-u',str(HERE/'paths31.py'),'job','--scene',str(index),'--method',method,'--seed-index',str(seed)],cwd=WORKTREE,env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
                identity=process(p.pid);assert identity;save(OUT/'HOST/offline_jobs'/('p1_'+stem+'.json'),identity)
                code=p.wait()
            if code:raise RuntimeError('Offline search worker failed; preserved log at '+str(log))
            return json.loads(target.read_text())
        tasks=[(method,seed)for method in config['methods']for seed in(0,1)]
        with concurrent.futures.ThreadPoolExecutor(max_workers=4)as pool:done=list(pool.map(child,tasks))
        found=[r for r in done if r['status']=='有路'];best=min(found,key=lambda r:r['active_s'])if found else None
        aggregate=dict(index=index,category=s['category'],split=s['split'],status='有路'if found else'未定',attempts=4,active_search_s=sum(r['active_s']for r in done),witness=best)
        save(folder/('%02d_summary.json'%index),aggregate);results.append(aggregate)
        save(BASE/'progress.json',dict(completed_scenes=position+1,total=13,development_completed=min(position+1,3),test_completed=max(0,position-2),wall_ns=time.time_ns(),running=False))
        print('P1_DEVELOPMENT_SCENE',index,aggregate['status'],flush=True)if s['split']=='development'else print('P1_TEST_GEOMETRY_AGGREGATE_PROGRESS',position-2,'/10',flush=True)
    save(BASE/'development.json',dict(rows=[r for r in results if r['split']=='development']))
    # Preserve already-certified test witnesses from previous exact checks;
    # only 10 unresolved scenes consume this round's search budget.
    lookup={r['index']:r for r in results if r['split']=='test'}
    for p in old.glob('*.json'):
        r=json.loads(p.read_text());status=lookup[r['index']]['status']if r['index']in lookup else'有路'
        counts.setdefault(r['category'],{});counts[r['category']][status]=counts[r['category']].get(status,0)+1
    seal=BASE/'test_search_sealed.zip'
    with zipfile.ZipFile(seal,'w',zipfile.ZIP_DEFLATED)as z:
        for p in sorted(private.iterdir()):
            info=zipfile.ZipInfo(p.name,date_time=(1980,1,1,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED;z.writestr(info,p.read_bytes())
    save(BASE/'test_counts.json',dict(counts=counts,sealed_sha256=sha(seal),searched=10,carried_forward_certified=19,test_scenes=29,only_geometry_no_planner=True))
    save(BASE/'completed.json',dict(qualified=True,scenes=13,searches=52,wall_ns=time.time_ns(),all_processes_joined=True))
    print('P1_GEOMETRY_SEARCH_COMPLETE',flush=True)
if __name__=='__main__':run()

"""One-command retained-input paper v1 rebuild; missing experiments explicit."""
import csv,io,shutil,subprocess,sys,zipfile
import numpy as np
from round26_common import *

class Package:
    def __init__(self):self.folder=OUT/'PKG/v1';self.inputs={};self.tables=[]
    def source(self,path):
        p=Path(path);self.inputs[str(p)]=dict(file=str(p),sha256=sha(p));return p
    def table(self,name,value):
        p=self.folder/(name+'.json');save(p,value);self.tables.append(dict(name=name,file=str(p),sha256=sha(p)))

def historical(pkg):
    manifest=R26/'PKG/v0/manifest.json';before=json.loads(pkg.source(manifest).read_text())
    hashes={r['name']:sha(r['file'])for r in before['outputs']}
    env=dict(os.environ,PYTHONPATH=str(WORKTREE/'experiments/viscdf_round26')+':'+str(WORKTREE/'experiments/viscdf_round25'))
    command=['/usr/bin/python3','-u','-c','import paper_tables; paper_tables.run()']
    log=pkg.folder/'historical_rebuild.log';log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('w')as f:subprocess.run(command,cwd=WORKTREE,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    after=json.loads(manifest.read_text());checks=[]
    for row in after['outputs']:
        current=sha(row['file']);equal=current==hashes[row['name']]
        checks.append(dict(name=row['name'],before_sha256=hashes[row['name']],after_sha256=current,equal=equal))
        if not equal:raise RuntimeError('Retained historical table changed: '+row['name'])
        pkg.table('historical/'+row['name'],json.loads(pkg.source(row['file']).read_text()))
    for row in after['inputs']:
        if sha(row['file'])!=row['sha256']:raise RuntimeError('Historical input changed after replay')
        pkg.source(row['file'])
    pkg.table('historical_rebuild_verification',dict(passed=True,tables=checks,inputs=len(after['inputs']),
        script_sha256=sha(pkg.source(WORKTREE/'experiments/viscdf_round26/paper_tables.py'))))

def offline(pkg):
    from host_metrics import rtf_from_csv
    old=json.loads(pkg.source(R27/'revision_C/OFF/HOST_R.json').read_text());rows=[]
    for expected in old['rows']:
        tag=expected['tag'];folder=R26/'windows'/tag
        source=pkg.source(folder/'host_census.jsonl');samples=[json.loads(l)for l in source.read_text().splitlines()]
        if sha(source)!=expected['census_sha256']:raise RuntimeError('HOST original census differs')
        foreign=any(r['foreign_computation']or r['errors']for r in samples)
        paused=all(r.get('GEN_pause_active')and all(p['state']in('T','t')for p in r['stopped_GEN_members'])for r in samples)
        result=json.loads(pkg.source(folder/'result.json').read_text());clock=result['clock']
        timing=pkg.source(R26/'windows/timing'/tag/'clock_pairs.csv');rtf=rtf_from_csv(timing.read_text(),clock)
        if foreign!=expected['other_background_compute']or not paused:raise RuntimeError('HOST status differs')
        if not np.allclose([rtf['minimum'],rtf['median']],[expected['RTF_min'],expected['RTF_median']],rtol=0,atol=1e-12):raise RuntimeError('HOST RTF replay differs')
        rows.append(dict(tag=tag,background='已暂停',other_background_compute=foreign,RTF_min=rtf['minimum'],RTF_median=rtf['median'],samples=len(samples)))
    pkg.table('HOST_R',dict(complete=len(rows)==81,rows=rows,problem_windows=[r['tag']for r in rows if r['other_background_compute']]))
    pool=pkg.source(ROOT/'experiments/phase_e_static_baseline_20261030/template/fixed/runtime_inputs/phase_e_goal_sampling/phase_e_obstacle_goal_pool_30.json')
    tasks=json.loads(pool.read_text())['cases'];manifest=pkg.source(OUT/'GEN/final_manifest.json');scenes=json.loads(manifest.read_text())['scenes']
    prior=json.loads(pkg.source(R27/'revision_C/OFF/task_overlap.json').read_text());oldrows={r['scene']:r for r in prior['rows']};rows=[]
    for s in scenes:
        with np.load(pkg.source(s['path_file']))as z:q0=z['q0'].copy();qgoal=z['qgoal'].copy()
        distances={case:float(np.max(np.abs(np.r_[q0-np.asarray(tasks[int(case)]['initial_q']),qgoal-np.asarray(tasks[int(case)]['terminal_best_q'])])))for case in prior['unique_comparison_tasks']}
        same=[case for case,d in distances.items()if d<=1e-9]
        if same!=oldrows[s['index']]['same_pairs']or any(abs(v-oldrows[s['index']]['max_abs_joint_difference_rad'][k])>1e-12 for k,v in distances.items()):raise RuntimeError('Task overlap replay differs')
        rows.append(dict(scene=s['index'],case=s['case'],category=s['category'],split=s['split'],same_pairs=same,max_abs_joint_difference_rad=distances))
    pkg.table('task_overlap',dict(rows=rows,total=39,same_pairs=sum(bool(r['same_pairs'])for r in rows),
        new_test_pairs=sum(not r['same_pairs']and r['split']=='test'for r in rows),tolerance_rad=1e-9))
    # The entire packet was replayed during the historical reconstruction;
    # retain the independently derived failure explanation and bind its source.
    failed=json.loads(pkg.source(R27/'revision_C/OFF/F0L_unreached.json').read_text())
    packet=pkg.source(R26/'paper_windows/round26'/(failed['tag']+'.zip'))
    if sha(packet)!=failed['source_packet_sha256']:raise RuntimeError('Failure source packet differs')
    with zipfile.ZipFile(packet)as z:
        result=json.loads(z.read('window/result.json'))
        if result['reached']or abs(result['d_min_m']*1000-failed['d_min_mm'])>1e-12:raise RuntimeError('Failure retained result differs')
    from failure_rebuild28 import run as rebuild_failure
    pkg.table('F0L_unreached',rebuild_failure(pkg,failed,packet,pool))

def current(pkg):
    from speed28 import summary
    from input_geometry28 import describe
    pkg.table('speed_input_description',describe(pkg))
    files=[]
    for path in sorted((OUT/'SPD/timings').glob('*.npz')):
        if '.checkpoint.'in path.name:continue
        with np.load(pkg.source(path))as z:a=z['milliseconds'].copy()
        if a.shape!=(5,10000)or not np.isfinite(a).all():raise RuntimeError('Incomplete query timing')
        files.append(str(path))
    # Reuse the exact NumPy environment that produced the timing summaries.
    # NumPy1.17 and2.2 differ by one last-bit interpolation rounding in some
    # per-repetition percentiles; do not weaken equality or change old values.
    code=('import json,sys,numpy as np; from speed28 import summary; rows=[]\n'
        'for name in json.loads(sys.argv[1]):\n'
        ' with np.load(name)as z:a=z["milliseconds"].copy()\n'
        ' from pathlib import Path\n'
        ' rows.append(dict(method=Path(name).stem,pooled=summary(a.ravel()),repetitions=[summary(v)for v in a]))\n'
        'print(json.dumps(dict(numpy=np.__version__,python=sys.executable,rows=rows)))')
    output=subprocess.check_output([str(Path('/home/zhicheng/miniconda3/envs/ncdf_l4c/bin/python')),'-c',code,json.dumps(files)],text=True)
    percentile_environment=json.loads(output);speeds=percentile_environment['rows']
    measurement=json.loads(pkg.source(OUT/'SPD/results.json').read_text())
    for row in speeds:
        expected=next(r for r in measurement['single_query']if r['method']==row['method'])
        if row['pooled']!=expected['pooled']or row['repetitions']!=expected['repetitions']:raise RuntimeError('SPD table replay differs')
    pkg.table('query_speed',dict(rows=speeds,decision=json.loads(pkg.source(OUT/'SPD/decision.json').read_text()),
        plan_sha256=sha(pkg.source(OUT/'SPD/plan.json')),missing=measurement['missing'],qualified=False,
        percentile_environment={k:v for k,v in percentile_environment.items()if k!='rows'}))
    replay=OUT/'ETP/replay/result_v13.json';r=json.loads(pkg.source(replay).read_text())
    for item in r['inputs']:
        if sha(pkg.source(item['file']))!=item['sha256']:raise RuntimeError('EtP replay input differs')
    if r['manifest_sha256']!=sha(pkg.source(OUT/'c/native_EtP_v13.json')):raise RuntimeError('EtP replay build differs')
    pkg.table('EtP_offline_replay',r)
    pkg.table('round28_missing_experiments',dict(GEN_development=dict(required=10,completed=0),EtP_development=dict(required=10,completed=0),
        AV_rehearsals=dict(required=2,completed=0),test_windows=dict(required=116,completed=0),
        reason='P0 deployment line stopped after repeated freshness failures; no new task/rehearsal starts; offline results cannot replace them',
        deployment_line_stop=json.loads(pkg.source(OUT/'P0/line_stop.json').read_text())))

def run(skip_historical=False):
    pkg=Package();pkg.folder.mkdir(parents=True,exist_ok=True)
    if skip_historical:raise RuntimeError('Paper v1 requires real historical reconstruction, no skip mode')
    historical(pkg);offline(pkg);current(pkg)
    save(pkg.folder/'manifest.json',dict(schema=1,version='v1',one_command='python3 experiments/viscdf_round29/package28.py',
        reproducible_available_tables=True,whole_round_complete=False,inputs=list(pkg.inputs.values()),outputs=pkg.tables,
        missing=['GEN-dev10','R-EtP and EtP-dev10','AV-R/AV-RG generated-scene rehearsals','116 test windows','Complete selection-decision speed comparison'],
        source_sha256=sha(__file__),wall_ns=time.time_ns()))
    print('Paper v1 available tables rebuilt',len(pkg.tables),'missing experiments explicitly listed',flush=True)

if __name__=='__main__':
    with allocation('Round28 one-command paper v1 retained-input rebuild; no Gazebo'):run()

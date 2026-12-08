"""One-command paper v2 replay from retained inputs; missing fields stay missing."""
import subprocess,sys,zipfile
from round26_common import *

class Package:
    def __init__(self):self.folder=OUT/'PKG/v2';self.inputs={};self.tables=[];self.folder.mkdir(parents=True,exist_ok=True)
    def source(self,p):
        p=Path(p);self.inputs[str(p)]=dict(file=str(p),sha256=sha(p));return p
    def table(self,name,value):
        p=self.folder/(name+'.json');save(p,value);self.tables.append(dict(name=name,file=str(p),sha256=sha(p)))

def timing_replay(pkg):
    files=list(sorted((R28/'SPD/timings').glob('*.npz')))+list(sorted((OUT/'SPD/timings29').glob('*.npz')))
    files=[p for p in files if'.checkpoint.'not in p.name]
    for p in files:pkg.source(p)
    # Preserve exact percentile interpolation in the original deployment NumPy.
    code='import json,sys,numpy as np;from speed28 import summary;out=[]\nfor p in json.loads(sys.argv[1]):\n with np.load(p)as z:a=z["milliseconds"].copy()\n out.append(dict(file=p,pooled=summary(a.ravel()),repetitions=[summary(v)for v in a]))\nprint(json.dumps(out))'
    env=dict(os.environ,PYTHONPATH=str(Path(__file__).parent))
    output=subprocess.check_output(['/home/zhicheng/miniconda3/envs/ncdf_l4c/bin/python','-c',code,json.dumps([str(p)for p in files])],env=env,text=True)
    rows=json.loads(output)
    for row in rows:
        reference=json.loads(pkg.source(Path(row['file']).with_suffix('.json')).read_text())
        if row['pooled']!=reference['pooled']or row['repetitions']!=reference['repetitions']:raise RuntimeError('Recorded timing percentile replay differs')
    pkg.table('query_timing',dict(rows=rows,uniform_limitation='Round28 uniform UNKNOWN:99.75% outside all true sensor frusta',V1_labels='Training FOV/range only, no occlusion',gradient_status='Separate measured7-joint and10-input gradient table; no inference from forward times'))
    batch_rows=[];batch_sources=[]
    for batch in [OUT/'SPD/batches29.json',OUT/'SPD/batches29_online_supplement.json']:
        if not batch.exists():continue
        value=json.loads(pkg.source(batch).read_text());batch_rows+=value['rows'];batch_sources.append(dict(file=str(batch),sha256=sha(batch),actual_online_batch_histogram=value['actual_online_batch_histogram']))
    if batch_rows:
        code='import json,sys;from speed28 import summary;rows=json.loads(sys.argv[1]);print(json.dumps([summary(r["milliseconds"])for r in rows]))'
        actual=json.loads(subprocess.check_output(['/home/zhicheng/miniconda3/envs/ncdf_l4c/bin/python','-c',code,json.dumps(batch_rows)],env=env,text=True))
        if actual!=[r['summary']for r in batch_rows]:raise RuntimeError('Batch percentile replay differs')
        pkg.table('batch_timing',dict(rows=batch_rows,sources=batch_sources,all_retained_timings_included=True))
    for path in [OUT/'SPD/plan29.json',OUT/'SPD/implementation_addendum29.json',OUT/'SPD/frustum_input_feasibility_addendum.json',OUT/'SPD/input_sources29.json',OUT/'SPD/measurement_implementation_final29.json',OUT/'SPD/online_batch_supplement_prereg.json']:
        if path.exists():pkg.source(path)
    gradient=json.loads(pkg.source(OUT/'SPD/gradient_results29.json').read_text());plan=pkg.source(OUT/'SPD/gradient_plan29.json');inputs=pkg.source(OUT/'SPD/gradient_inputs29.npz');codefile=pkg.source(WORKTREE/'experiments/viscdf_round29/gradient29.py')
    if sha(plan)!=gradient['plan_sha256']or sha(inputs)!=gradient['input_sha256']or sha(codefile)!=json.loads(plan.read_text())['source_sha256']:raise RuntimeError('Gradient plan/input/source differs')
    files=[]
    for row in gradient['rows']:
        f=pkg.source(row['raw_file']);files.append(str(f))
        if sha(f)!=row['raw_sha256']or row['start_wall_ns']<=json.loads(plan.read_text())['wall_ns']:raise RuntimeError('Gradient timing provenance differs')
    code='import json,sys,numpy as np;from speed28 import summary;out=[]\nfor p in json.loads(sys.argv[1]):\n with np.load(p)as z:a=z["milliseconds"].copy();g=z["gradients"].copy()\n assert a.shape==(5,2000) and np.isfinite(a).all() and np.isfinite(g).all()\n out.append(dict(summary=summary(a.ravel()),repetitions=[summary(v)for v in a],nonzero_fraction=float(np.any(g!=0,axis=2).mean())))\nprint(json.dumps(out))'
    actual=json.loads(subprocess.check_output(['/home/zhicheng/miniconda3/envs/ncdf_l4c/bin/python','-c',code,json.dumps(files)],env=env,text=True))
    for got,want in zip(actual,gradient['rows']):
        if any(got[k]!=want[k]for k in('summary','repetitions','nonzero_fraction')):raise RuntimeError('Gradient raw-data replay differs')
    pkg.table('gradient_timing',gradient)

def run():
    pkg=Package()
    from historical_rebuild29 import run as historical
    old=historical()
    for row in old['inputs']:
        if sha(pkg.source(row['file']))!=row['sha256']:raise RuntimeError('Historical retained input changed')
    for row in old['outputs']:pkg.table('historical/'+row['name'],json.loads(pkg.source(row['file']).read_text()))
    pkg.table('historical_verification',json.loads(pkg.source(pkg.folder/'historical/verification.json').read_text()))
    from package28 import offline
    offline(pkg)
    from summary29 import development as gen
    from etp_summary29 import run as etp
    pkg.table('GEN_development',gen());pkg.table('EtP_development',etp())
    from hold_events29 import run as holds
    pkg.table('native_hold_wait_evidence',holds())
    from paper_bundle import replay
    retained=[]
    for path in sorted((OUT/'paper_windows/round29').glob('*.zip')):
        pkg.source(path)
        with zipfile.ZipFile(path)as z:manifest=json.loads(z.read('manifest.json'))
        proof=replay(29,manifest['tag'])
        if not proof['passed']:raise RuntimeError('New packet replay failed')
        retained.append(dict(tag=manifest['tag'],packet_sha256=sha(path),actual=proof['actual_recomputed_fields']))
    pkg.table('round29_retained_replay',dict(rows=retained,all_equal=True))
    timing_replay(pkg)
    for path in [OUT/'SPD/hardware29.json',OUT/'SPD/actual_targets.npz',OUT/'SPD/inside_frustum.npz',WORKTREE/'experiments/viscdf_round29/speed29.py']:
        pkg.source(path)
    pkg.table('query_hardware',json.loads((OUT/'SPD/hardware29.json').read_text()))
    for name,path in [('diagnostic_ladder',OUT/'DR/ladder_conclusion.json'),('test_gate',OUT/'GATE/test.json'),('EtP_replay_inheritance',OUT/'DR/EtP_v13_replay_inheritance.json')]:
        if path.exists():pkg.table(name,json.loads(pkg.source(path).read_text()))
    coverage=[]
    for p in sorted((OUT/'SMOKE/qualified').glob('*.json')):coverage.append(json.loads(pkg.source(p).read_text()))
    pkg.table('deployment_smoke_coverage',coverage)
    compression=OUT/'minimum_history/summary.json'
    if compression.exists():
        value=json.loads(pkg.source(compression).read_text())
        for row in value['rows']:
            if sha(pkg.source(row['archive']))!=row['archive_sha256']:raise RuntimeError('Named historical archive changed')
        pkg.table('named_historical_compression',value)
    missing=['116 test windows: GEN development did not pass the frozen gate','Frozen F0L full-search request-to-result wall time unpublished','Full selection candidate pool and query-to-map binding unpublished']
    save(pkg.folder/'manifest.json',dict(version='v2',one_command='python3 experiments/viscdf_round29/package29.py',available_tables_recomputed=True,inputs=list(pkg.inputs.values()),outputs=pkg.tables,missing=missing,source_sha256=sha(__file__),wall_ns=time.time_ns(),historical_data_not_modified=True))
    print('PAPER_V2',len(pkg.tables),'tables',len(pkg.inputs),'inputs; missing fields explicit',flush=True)

if __name__=='__main__':
    with allocation('Round29 paper v2 one-command retained-data rebuild; no Gazebo'):run()

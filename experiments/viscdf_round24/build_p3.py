"""Isolated candidate build. Building never qualifies S2/S3/S4 or launches ROS.

Observation cohort artifacts/source snapshots are never overwritten.
"""
import importlib.util,json,os,shlex,subprocess,sys,types
from round24_common import *

def tracker():
    source=WORKTREE/'experiments/viscdf_round22/build_native.py';saved=sys.modules.get('common')
    shim=types.ModuleType('common')
    for k,v in dict(ROOT=ROOT,WORKTREE=WORKTREE,OUT=OUT/'P3',sha=sha,save=save).items():setattr(shim,k,v)
    sys.modules['common']=shim
    try:
        spec=importlib.util.spec_from_file_location('_p3_tracker_build',source);builder=importlib.util.module_from_spec(spec);spec.loader.exec_module(builder)
    finally:
        if saved is None:sys.modules.pop('common',None)
        else:sys.modules['common']=saved
    builder.FOLDER=TMP/'P3_tracker';builder.FOLDER.mkdir(exist_ok=True)
    original=subprocess.run
    def command(args,*a,**kw):
        if '-c' in args:
            output=args[args.index('-o')+1];args=[*args,'-MMD','-MF',output+'.d']
        return original(args,*a,**kw)
    builder.subprocess.run=command
    try:result=builder.build('trajectory_execution_manager_node')
    finally:builder.subprocess.run=original
    dependencies={}
    for p in builder.FOLDER.rglob('*.d'):
        text=p.read_text().replace('\\\n',' ');tokens=shlex.split(text.split(':',1)[1])
        for token in tokens:
            f=Path(token)
            if not f.is_absolute():f=ROOT/'outputs/r1_unknown_task_lookahead_20261117/baseline/fixed/runtime/build/egocentric_arm_planner'/f
            if f.is_file():dependencies[str(f.resolve())]=sha(f)
    if any('brake_' in p and '_b3' in p for p in dependencies):raise RuntimeError('B3 reached P3 tracker')
    result['source_dependencies']=dependencies;save(OUT/'P3/build/trajectory_execution_manager_node.json',result)
    return result

def stock():
    old=json.loads((OUT/'TB2/actuation_candidate_build.json').read_text());command=old['command'];folder=TMP/'P3_native';folder.mkdir(exist_ok=True)
    dest=folder/'libtb2_stock_output_gate.so';temporary=Path(str(dest)+'.new');source=WORKTREE/'experiments/viscdf_round24/tb2_stock_output_gate.cpp'
    command=[word.replace(str(ROOT/'.worktrees/viscdf-fplus-round23'),str(WORKTREE)) for word in command]
    command=[str(source) if word.endswith('/tb1_stock_output_gate.cpp') else word for word in command]
    command[command.index('-o')+1]=str(temporary)
    dependencies=folder/'stock_gate.d'
    command[1:1]=['-I'+str(WORKTREE/'experiments/viscdf_round23'),'-I'+str(WORKTREE/'src/care_velocity_controller/include'),'-MMD','-MF',str(dependencies)]
    subprocess.run(command,check=True);os.replace(temporary,dest)
    if any(t in dependencies.read_text() for t in ('brake_bound_b3','brake_table_b3','brake_safety_b3')):raise RuntimeError('B3 reached output layer')
    deps={str(Path(p).resolve()):sha(p) for p in shlex.split(dependencies.read_text().replace('\\\n',' ').split(':',1)[1]) if Path(p).is_file()}
    result=dict(file=str(dest),sha256=sha(dest),command=command,source_dependencies=deps,controller_plugin_replaced=False,stock_libraries=old.get('stock_libraries'),qualified=False)
    save(OUT/'P3/build/stock_gate.json',result);return result

def run():
    from build_native import build
    for target in ('tb2_online','tb2_monitor_node','tb2_signoff_bench_node','trajectory_vbc_selector_temporal_cluster_node'):build(target,p3=True)
    tracker();stock()
    # CF reference audit alone uses its own new adapter. It cannot change an
    # observation cohort binary or the original CF_M adapter's SHA.
    build('tb2_reference')
    save(OUT/'P3/candidate_built.json',dict(qualified=False,S2_S3_S4_not_run=True,source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=WORKTREE,text=True).strip(),canonical_motion_sha256=sha(WORKTREE/'src/care_confidence_map/include/care_confidence_map/tb1_motion.hpp'),e_M_sha256=sha(OUT/'TB2/e_M.json'),e_S_sha256=sha(OUT/'TB2/e_S.json')))

if __name__=='__main__':
    with allocation('P3 isolated candidate native compilation'):run()

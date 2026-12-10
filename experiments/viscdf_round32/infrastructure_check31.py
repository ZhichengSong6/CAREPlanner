"""Check real auxiliary entrypoints and arguments without creating experiment data."""
import importlib,inspect,sys,tempfile
from common31 import *

FUNCTIONS={
 'f2_metrics32':('export',lambda a:((a[0],),{})),
 'finalize_window':('run',lambda a:((a[0],),dict(closed_review='--closed-review'in a))),
 'f1_finalize31':('run',lambda a:((a[0],),dict(closed_review='--closed-review'in a))),
 'bind_capture31':('bind',lambda a:((a[0],),{})),
 'attribution29':('inspect',lambda a:((a[0],),{})),
 'retention29':('normal',lambda a:((a[0],),{})),
 'host_monitor':('run',lambda a:((a[0],int(a[1])),{})),
 'ladder29':('child',lambda a:((a[1],),{})),
 'ladder_observe':('sample',lambda a:((a[0],int(a[1])),{})),
 'planner_trace_observer29':('run',lambda a:((a[0],),{}))}

def entry(name,arguments):
    args=[v for v in arguments if v!='--infrastructure-check']
    module=sys.modules['__main__'];function,convert=FUNCTIONS[name];pos,kw=convert(args)
    inspect.signature(getattr(module,function)).bind(*pos,**kw)
    # Import the same local dependencies before a live run, without entering
    # scoring loops that require physics/ROS data not produced until a window.
    dependencies={
      'f2_metrics32':['common31'],
      'f1_finalize31':['window_score','online_viscdf_audit','rehearsal_qualification','window_storage','qualify_records','decision_export29'],
      'finalize_window':['window_score','online_viscdf_audit','rehearsal_qualification','window_storage','qualify_records','decision_export29'],
      'bind_capture31':[], 'attribution29':[],
      'retention29':['wall29','paper_bundle','minimum29','static29','audit_runtime'],
      'host_monitor':['host_control'], 'ladder29':[],
      'ladder_observe':[], 'planner_trace_observer29':[]}
    for dependency in dependencies[name]:importlib.import_module(dependency)
    if name=='ladder29':getattr(module,function)(*pos,dry_run=True)
    print('INFRASTRUCTURE_ENTRY_PASS',name,args,flush=True)

def writable(directory):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryFile(dir=directory)as f:f.write(b'Round31 infrastructure probe');f.flush();os.fsync(f.fileno())
    return str(directory)

def verify(prepared,row):
    """Called after actual preparation/trace installation/gate, before any launch."""
    from paths_config31 import HERE,CONFIG_FILE,SYSTEM_PYTHON,CONDA_PYTHON,TRACE_METHOD_PROOF,PRODUCTION_GPU_PYTHON
    from p0_driver31 import environment
    import subprocess
    folder=OUT/'windows'/prepared['tag'];private=Path(prepared['folder']);runtime=private/'baseline/fixed/runtime'
    manifest=OUT/'c'/row['native_record'];assert sha(manifest)==prepared['native_manifest_sha256'];identity=json.loads(manifest.read_text())
    files=[CONFIG_FILE,SYSTEM_PYTHON,CONDA_PYTHON,TRACE_METHOD_PROOF,manifest,Path(prepared['environment']['CARE_ROUND25_REGISTRATION_FILE'])]
    files.extend(Path(v['file'])for v in identity['binaries'].values())
    files.extend(Path(identity['source_tree'])/p for p in identity['changed_sources'])
    for p in files:assert p.is_file(),'Missing actual launch input: '+str(p)
    for key,value in prepared['environment'].items():
        if key.endswith(('_FILE','_PATH'))and isinstance(value,str)and value.startswith('/'):
            p=Path(value)
            # Audit files are output artifacts; all other existing path-valued
            # configuration remains checked by actual preparation/static gates.
            if not p.exists()and('AUDIT'in key or 'EVIDENCE'in key):writable(p.parent)
    destinations=[folder,runtime,OUT/'qualification',OUT/'decision_audit'/prepared['tag'],OUT/'VisCDF_online'/prepared['tag'],OUT/'compression29',TMP/'full_chain_dryrun']
    tag=prepared['tag'];commands=[
       ('ladder29',['--child',tag]),('ladder_observe',[str(folder),str(os.getpid())]),
       ('host_monitor',[str(folder),str(os.getpid())]),('planner_trace_observer29',[tag]),
       ('f1_finalize31'if row.get('f1_features')else'finalize_window',[tag,'--closed-review']),('bind_capture31',[tag]),
       ('attribution29',[tag]),('retention29',[tag])]
    if row.get('incremental_variant'):commands.append(('f2_metrics32',[tag]))
    evidence=[]
    gpu=subprocess.run([str(PRODUCTION_GPU_PYTHON),'-c','import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'],cwd=os.getcwd(),capture_output=True,text=True,check=True)
    for name,args in commands:
        script=HERE/(name+'.py');assert script.is_file()
        env=environment();env['PYTHONPATH']=env['PYTHONPATH']+':'+str(LEGACY_CHECKOUT/'scripts')+':'+str(LEGACY_CHECKOUT/'experiments/online_handoff_612')+':'+str(ROOT/'experiments/unknown_task_lookahead_20261117')+':'+str(ROOT/'experiments/unknown_task_lookahead_20261117/revisions/terminal_brake_followup')
        result=subprocess.run([str(SYSTEM_PYTHON),'-u',str(script),*args,'--infrastructure-check'],cwd=os.getcwd(),env=env,capture_output=True,text=True)
        evidence.append(dict(helper=name,arguments=args,returncode=result.returncode,stdout=result.stdout,stderr=result.stderr,source_sha256=sha(script)))
        assert result.returncode==0,'Actual auxiliary entry failed: '+name+' '+result.stderr
    reviewed=json.loads((OUT/'DA/runtime_review.json').read_text())
    receipt=dict(qualified=True,wall_ns=time.time_ns(),cwd=os.getcwd(),tag=tag,native_manifest_sha256=sha(manifest),path_config_sha256=sha(CONFIG_FILE),auxiliary_sources={r['file']:r['sha256']for r in reviewed['rows']},input_files=[dict(file=str(p),sha256=sha(p))for p in files],output_directories=[writable(p)for p in destinations],actual_entry_calls=evidence,
        production_GPU_preflight=gpu.stdout.strip(),scope='Actual registry/prepare/readiness installation/planner trace patch/launch gates and production CUDA preflight exercised. Each auxiliary entry imported and validated real argument binding; post-window numerical scoring is deferred until its real producer data exist.',Gazebo_started=False,arm_count=0,motion_count=0,counts_as_start=False)
    path=OUT/row.get('incremental_variant','F1')/'checks/full_chain'/('run_'+str(receipt['wall_ns'])+'.json');save(path,receipt)
    print('F1_FULL_CHAIN_DRYRUN_PASS',os.getcwd(),tag,flush=True)
    return receipt

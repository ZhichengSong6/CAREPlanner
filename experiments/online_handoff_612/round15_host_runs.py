"""Run the three registered 30 sim-s host diagnostics; never score them as task windows."""
import argparse,copy,fcntl,os,subprocess,re,json
from pathlib import Path
import numpy as np
from zipfile import ZipFile
from run_round8_regression import STUDY,load,save,immutable,digest
from run_round11_b import arguments,gates,tag_for


def prepare(root):
    out=root/STUDY/'612_round15';old=load(root/STUDY/'612_round14/h/preregistration.json')['rows'][0];native=load(root/STUDY/'612_round14/c/native_g.json')
    immutable(out/'c/native_d.json',native);build=root/'.runtime_tmp/c625_build'/native['pipeline'];build.mkdir(exist_ok=True,parents=True)
    previous=root/'.runtime_tmp/c624_build'/native['pipeline']
    for name in ('tree','native','safety'):
        p=build/name
        if not p.exists():p.symlink_to((Path(native['source_tree']) if name=='tree' else previous/name).resolve(strict=True),target_is_directory=True)
    rows=[dict(old,round=15,series='d',stage='b',group=group,diagnostic=True,host_probe=True,probe_sim_s=30,idle=group=='DIdle',full_contacts=group!='DNoContacts',native_record='native_d.json') for group in ('DIdle','DNoContacts','DTask')]
    path=out/'d/preregistration.json';immutable(path,dict(rows=rows,scope='30 simulation-second implementation diagnostics, not 60-second task windows'));return path,rows


def run(root,group,refresh=False):
    registration,rows=prepare(root);row=next(x for x in rows if x['group']==group);folder=registration.parent;stem=tag_for(row,1);tag=stem
    receipt=folder/(stem+'.json')
    if receipt.exists() and not refresh:return load(receipt)
    if refresh:tag=load(receipt)['tag']
    else:
        attempt=1
        while (root/'.runtime_tmp'/tag).exists() and not (folder/'timing'/tag/'task_clock.json').exists():
            cleanup=root/'.runtime_tmp'/tag/'supervisor.cleanup.json'
            if not cleanup.exists() or load(cleanup)['remaining']:raise ValueError('Uncleaned host attempt '+tag)
            save(folder/'invalid_attempts'/(tag+'.json'),dict(tag=tag,reason='No completed 30sim measurement; retained startup log',log=str(folder/(tag+'.log'))))
            attempt+=1;tag=tag_for(row,attempt)
    if refresh and not (folder/'timing'/tag/'task_clock.json').exists():raise ValueError('Refresh cannot launch a host measurement')
    directory,cmd,env=arguments(root,folder,registration,row,tag,renderer_settings=gates(root,row)['launch_env'])
    env['CARE_FULL_WORLD_CONTACTS']=str(row['full_contacts']).lower();save(folder/(tag+'_launch.json'),dict(argv=cmd,environment=env))
    log=folder/(tag+'.log')
    clock_path=folder/'timing'/tag/'task_clock.json'
    if not clock_path.exists():
        with log.open('x') as f:rc=subprocess.run(cmd,cwd=root,env={**os.environ,**env},stdout=f,stderr=subprocess.STDOUT).returncode
    else:rc=None
    if not clock_path.exists():raise RuntimeError('Host probe did not complete: '+str(log))
    clock=load(clock_path);start=clock['arm_clock_ns'];end=start+30_000_000_000
    if clock.get('clock_domain')!='sim' or abs(clock['target_sim_duration_s']-30)>1e-8 or clock['completion_clock_ns']<end:
        raise ValueError('Incomplete 30 simulation-second host measurement')
    cleanup=load(root/'.runtime_tmp'/tag/'supervisor.cleanup.json')
    if cleanup.get('remaining'):raise ValueError('Host probe has remaining owned processes')
    samples=[r for r in map(json.loads,(clock_path.parent/'host_threads.jsonl').read_text().splitlines()) if start<=r['ros_ns']<=end]
    gpu=[];threads={}
    for r in samples:
        if r['gpu_status']==0:gpu.append(float(r['gpu'].split(',')[0]))
        for t in r['threads']:
            key=(t['role'],t['pid'],t['tid']);threads.setdefault(key,[]).append(t)
    summaries=[]
    from collections import Counter
    for (role,pid,tid),items in threads.items():
        cpu=[r['cpu_percent'] for r in items if r['cpu_percent'] is not None]
        summaries.append(dict(role=role,pid=pid,tid=tid,name=items[0]['name'],cpu_mean_percent=float(np.mean(cpu)) if cpu else None,
            run_queue_wait_s=sum(r['run_queue_wait_s'] or 0 for r in items),estimated_offcpu_s=sum(r['estimated_offcpu_s'] or 0 for r in items),wchan=dict(Counter(r['wchan'] for r in items))))
    runtime=root/'.runtime_tmp'/tag/'baseline/fixed/runtime';archive=next(runtime.glob('*live_'+tag+'.zip'));timings={}
    independent=sorted((runtime/'outputs/cdf_model_ab'/(tag+'_ros_logs')/'latest').glob('rosout.log*'))
    with ZipFile(archive) as z:
        lines=(line for p in independent for line in p.open(errors='replace')) if independent else z.read('logs/controlled.log').decode(errors='replace').splitlines()
        for line in lines:
            if '[MAP_PIPELINE]' not in line:continue
            f=dict(re.findall(r'(\w+)=([A-Za-z0-9_]+)',line.split('[MAP_PIPELINE]',1)[1]))
            if not {'received_ros_ns','complete_mono_ns','begin_mono_ns','lock_mono_ns','stage'}<=set(f):continue
            if f['stage'] not in ('ray_write','snapshot_query','snapshot_query_immutable') or not int(f['begin_mono_ns'])<=int(f['lock_mono_ns'])<=int(f['complete_mono_ns']):continue
            if start<=int(f['received_ros_ns'])<=end:
                timings.setdefault(f['stage'],[]).append([(int(f['complete_mono_ns'])-int(f['begin_mono_ns']))/1e6,(int(f['lock_mono_ns'])-int(f['begin_mono_ns']))/1e6])
    timings.setdefault('snapshot_query',[])
    result=dict(tag=tag,clock=clock,gpu_samples=len(gpu),gpu_mean_percent=float(np.mean(gpu)) if gpu else None,threads=summaries,
        map_queries={k:dict(n=len(v),hz=len(v)/30,p50_ms=float(np.percentile(np.array(v)[:,0],50)) if v else None,p99_ms=float(np.percentile(np.array(v)[:,0],99)) if v else None,lock_wait_p99_ms=float(np.percentile(np.array(v)[:,1],99)) if v else None) for k,v in timings.items()},
        diagnostic_contacts_enabled=row['full_contacts'],idle=row['idle'],measurement_s=30,task_evaluator_returncode=rc,
        scope='This is a complete 30 s host measurement, not a qualified task window. schedstat run-queue wait is measured; off-CPU is a 1 Hz CPU-delta estimate. Static safety contact guard remains enabled.')
    save(receipt,result);print(tag,'rtf',clock['rtf'],'gpu',result['gpu_mean_percent'],'map',result['map_queries'],flush=True);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);p.add_argument('--group',required=True,choices=['DIdle','DNoContacts','DTask']);p.add_argument('--refresh',action='store_true');a=p.parse_args()
    if a.refresh:run(a.workspace,a.group,refresh=True)
    else:
        with (a.workspace/STUDY/'612_round11/gazebo_series.lock').open('a') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);run(a.workspace,a.group)

"""Minimum evidence for a post-completion formatter error; never a task retry."""
import zipfile
from round26_common import *

def postprint(tag,core):
    marker=OUT/'aux_deviations'/(tag+'.json')
    if not marker.exists():return None
    folder=OUT/'windows'/tag;prepared=json.loads((folder/'prepared.json').read_text());private=Path(prepared['folder']);event=private/'supervisor.log';physics=folder/'physics.bin'
    event_ns=event.stat().st_mtime_ns;last_physics_ns=physics.stat().st_mtime_ns
    gz=[]
    for line in(folder/'host_census.jsonl').open():
        r=json.loads(line)
        if any(p['cmdline'].split(' ',1)[0].rsplit('/',1)[-1]=='gzserver'for p in r['permitted_foreground_processes']):gz.append(r['wall_ns'])
    if not gz or event_ns-max(gz)<=5000000000 or event_ns-last_physics_ns<=5000000000:
        raise RuntimeError('Postprint event overlaps live physics; preserve raw until an actual event clip is extracted')
    core=Path(core)
    with zipfile.ZipFile(core)as z:
        payload=z.read('window/physics.bin')
        if hashlib.sha256(payload).hexdigest()!=sha(physics):raise RuntimeError('Minimum set lacks entire original1ms physical stream')
    destination=OUT/'minimum_raw29'/tag;destination.mkdir(parents=True,exist_ok=True)
    link=destination/'core.zip'
    if not link.exists():os.link(core,link)
    sources=[marker,event,private/'baseline/runs'/(tag+'.json')]
    raw=Path(json.loads((folder/'result.json').read_text())['raw_run_directory']);runtime=raw.parents[3]
    log=runtime/'logs/c5_5_vbc_gcdf_regime'/raw.parent.name
    sources+=list(log.glob('*.log'))
    archive=destination/'postcollection_raw_logs.zip';rows=[]
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6)as z:
        for i,p in enumerate(sources):
            name=str(i)+'_'+p.name;z.write(p,name);rows.append(dict(name=name,file=str(p),sha256=sha(p),bytes=p.stat().st_size))
    with zipfile.ZipFile(archive)as z:
        for r in rows:
            if hashlib.sha256(z.read(r['name'])).hexdigest()!=r['sha256']:raise RuntimeError('Minimum raw log SHA mismatch')
    proof=dict(tag=tag,core=str(link),core_sha256=sha(link),full_original1ms_pre_post_physics_retained=True,full_physics_sha256=sha(physics),raw_logs=str(archive),raw_logs_sha256=sha(archive),rows=rows,
        event_wall_time_source='Last write time of the original supervisor log containing its terminal strict_success traceback; not a fabricated simulation timestamp.',event_log_last_write_wall_ns=event_ns,
        event_minus_last_physics_write_s=(event_ns-last_physics_ns)/1e9,event_minus_last_gz_census_s=(event_ns-max(gz))/1e9,
        raw_event_window='The formatter failed after actual simulation teardown. No simulation/sensor stream exists within the five-wall-second event neighborhood. Preserve complete original event logs, native run metadata, all physical1ms states, emitter/events and summaries in core; no synthetic sensor clip is created.',
        only_Round29_new_data=True,window_result_retained=True,source_error_not_erased=True)
    save(destination/'manifest.json',proof);print('POSTCOLLECTION_MINIMUM_PASS',tag,flush=True);return proof

"""Read native map samples, route return records and per-frame processing clocks."""
import argparse,json,re
from collections import Counter
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from audit_mount_envelope import open_bag,replay
from monitor_grid_replay import GRID,states_from_grid
from round14_prior_inputs import TAGS
from slow_motion_attribution import archive_case
from run_round8_regression import STUDY,load,save


def routes(root,tag,arm,end):
    trace=root/'.runtime_tmp'/tag/'baseline/fixed/runtime/outputs/cdf_model_ab'/(tag+'_observation.jsonl')
    counter=Counter()
    if trace.exists():
        for line in trace.open():
            item=json.loads(line);fields=item.get('fields',item)
            stamp=int(fields.get('ros_ns',round(item.get('ros_s',0.)*1e9)))
            if item.get('stage',item.get('event'))=='route_call_result' and arm<=stamp<=end:
                counter[(fields.get('generator',''),fields.get('method',''),fields.get('reason',''))]+=1
    return trace,counter


def evidence(root,stage,entry):
    out=root/STUDY/'612_round14';tag=entry['tag'];clock=load(out/stage/'timing'/tag/'task_clock.json');arm=clock['arm_clock_ns'];end=arm+60000000000
    _,archive,_=archive_case(root,tag);prior=None;samples={x:None for x in (.5,1.,5.)};process={};malformed=0
    rt=root/'.runtime_tmp'/tag/'baseline/fixed/runtime'
    independent=sorted((rt/'outputs/cdf_model_ab'/(tag+'_ros_logs')/'latest').glob('rosout.log*'))
    with ZipFile(archive) as z:
        with open_bag(z.read('run/geometry_observations.bag')) as bag:
            for _,msg,_ in bag.read_messages(topics=[GRID]):
                stamp=msg.header.stamp.to_nsec()
                if stamp>arm+5_300_000_000:break
                state=states_from_grid(msg)
                if stamp<=arm:prior=state==1
                for seconds in samples:
                    target=arm+int(seconds*1e9)
                    if stamp<=target and (samples[seconds] is None or stamp>samples[seconds]['grid_stamp_ns']):
                        samples[seconds]=dict(grid_stamp_ns=stamp,free_cells=int((state==1).sum()))
        lines=(line for path in independent for line in path.open(errors='replace')) if independent else z.read('logs/controlled.log').decode(errors='replace').splitlines()
        for line in lines:
            if '[MAP_PIPELINE]' not in line:continue
            f=dict(re.findall(r'(\w+)=([^ ]+)',line.split('[MAP_PIPELINE]',1)[1]))
            if not all(k in f for k in ('source_ns','stage','complete_mono_ns','begin_mono_ns')):malformed+=1;continue
            stamp=int(re.match(r'\d+',f['source_ns'])[0])
            if arm<=stamp<=end:
                process.setdefault(f['stage'],[]).append((int(re.match(r'\d+',f['complete_mono_ns'])[0])-int(re.match(r'\d+',f['begin_mono_ns'])[0]))/1e6)
    trace,route_counts=routes(root,tag,arm,end);route_calls=sum(route_counts.values())
    adapter=next(iter(rt.glob('logs/c5_5_vbc_gcdf_regime/*/run/valid_interval_rays.jsonl')),None)
    if adapter is None:adapter=next(iter(rt.rglob('valid_interval_rays.jsonl')),None)
    if adapter:
        for line in adapter.open():
            item=json.loads(line)
            if arm<=int(item.get('input_stamp_ns',0))<=end and 'output_wall_ns' in item:
                process.setdefault('adapter',[]).append((item['output_wall_ns']-item['received_wall_ns'])/1e6)
    expected=np.load(out/'p1'/TAGS[0]/'native_priors.npz')['large' if entry['group'] in ('M1','M1plus') else 'small']
    report=dict(tag=tag,free_samples={str(k):v for k,v in samples.items()},
        native_initial_free_cells=int(prior.sum()) if prior is not None else None,
        exact_registered_prior_matches=bool(np.array_equal(expected,prior)),
        prior_missing_ids=np.flatnonzero(expected&~prior).tolist() if prior is not None else None,
        prior_extra_ids=np.flatnonzero(prior&~expected).tolist() if prior is not None else None,
        pipeline_wall_ms={k:dict(n=len(v),p50=float(np.percentile(v,50)),p99=float(np.percentile(v,99))) for k,v in process.items() if v},
        route_calls=route_calls,route_return_reasons=[dict(generator=a,method=b,reason=c,count=n) for (a,b,c),n in route_counts.most_common()],
        route_trace_found=trace.exists(),adapter_trace=str(adapter) if adapter else None)
    report.update(pipeline_incomplete_records=malformed,pipeline_log_source=[str(p) for p in independent] if independent else ['archive:logs/controlled.log'])
    save(out/'evidence'/tag/'summary.json',report);print(tag,report['native_initial_free_cells'],report['exact_registered_prior_matches'],route_calls,flush=True)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);p.add_argument('--routes-only',action='store_true');a=p.parse_args();out=a.workspace/STUDY/'612_round14'
    for stage in ('c','g','h'):
        for file in sorted((out/stage/'attempts').glob('*.json')):
            rows=[x for x in load(file) if x.get('rtf')]
            if not rows:continue
            tag=rows[-1]['tag'];clock=load(out/stage/'timing'/tag/'task_clock.json');arm=clock['arm_clock_ns']
            if a.routes_only:
                path=out/'evidence'/tag/'summary.json';report=load(path);trace,counter=routes(a.workspace,tag,arm,arm+60000000000)
                report.update(route_calls=sum(counter.values()),route_return_reasons=[dict(generator=x,method=y,reason=z,count=n) for (x,y,z),n in counter.most_common()]);save(path,report)
                print(tag,report['route_calls'],flush=True)
            else:evidence(a.workspace,stage,rows[-1])

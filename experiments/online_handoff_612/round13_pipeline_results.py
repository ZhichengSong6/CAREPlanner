"""Join instrumented adapter publications and native map callback clock records."""
from collections import Counter,defaultdict
import json
from pathlib import Path
import re
import sys

import numpy as np


def quantile(values):
    return dict(n=len(values),p50=float(np.percentile(values,50)) if values else None,
                p99=float(np.percentile(values,99)) if values else None)


def report(folder):
    output={}
    for name in ('pipeline_corrected','pipeline_strict','pipeline_corrected_profiled'):
        directory=folder/name
        if not (directory/'cleanup.json').exists():continue
        entries=[json.loads(line) for line in (directory/'adapter.jsonl').read_text().splitlines()]
        packets=[e for e in entries if e.get('status')=='published']
        write=[]
        for line in (directory/'map.log').read_text().splitlines():
            if '[MAP_PIPELINE] stage=ray_write ' not in line:continue
            data=dict(re.findall(r'(\w+)=(\S+)',line.split('[MAP_PIPELINE]',1)[1]))
            write.append(data)
        produced=Counter(p['input_stamp_ns'] for p in packets)
        received=Counter(int(p['source_ns']) for p in write)
        callbacks_missing=sum((produced-received).values())
        cpu=defaultdict(list)
        arm_events=[json.loads(line) for line in (directory/'arm.jsonl').read_text().splitlines()]
        arm=next(e['state']['arm_ros_ns'] for e in arm_events if e['event']=='armed_bounded_initial_prior')
        active=[p['output_wall_ns'] for p in packets if arm<=p['input_stamp_ns']<=arm+5_000_000_000]
        bounds=(min(active)+1_000_000_000,max(active)) if active else None
        if (directory/'cpu.jsonl').exists():
            for line in (directory/'cpu.jsonl').read_text().splitlines():
                sample=json.loads(line)
                if bounds and bounds[0]<=sample['wall_ns']<=bounds[1]:
                    cpu[(sample['role'],sample['pid'])].append(sample['cpu_percent'])
        output[name]=dict(
            adapter_frames=len(entries),adapter_publications=len(packets),map_callbacks=len(write),
            adapter_to_map_unmatched_publications=callbacks_missing,
            adapter_to_map_unmatched_fraction=callbacks_missing/len(packets) if packets else None,
            adapter_callback_wall_ms=quantile([(e['output_wall_ns']-e['received_wall_ns'])/1e6 for e in packets
                                             if 'output_wall_ns' in e]),
            fused_stamp_to_map_complete_sim_ms=quantile([(int(e['completed_ros_ns'])-int(e['source_ns']))/1e6 for e in write]),
            map_callback_wall_ms=quantile([(int(e['complete_mono_ns'])-int(e['begin_mono_ns']))/1e6 for e in write]),
            map_lock_wait_wall_ms=quantile([(int(e['lock_mono_ns'])-int(e['begin_mono_ns']))/1e6 for e in write]),
            cpu_active_wall_bounds_ns=bounds,
            cpu=[dict(role=role,pid=pid,percent=quantile(samples)) for (role,pid),samples in cpu.items()],
            limitations=['Equal fused stamps are matched as a multiset.',
                         'Snapshot service latency and other subscribers require their own receive records.',
                         'CPU is restricted to post-arm packet publication wall times, excluding the first one-second sample interval; zero-CPU gzserver wrapper processes remain listed.'])
    (folder/'pipeline_results.json').write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps(output,indent=2))


if __name__=='__main__':report(Path(sys.argv[1]))

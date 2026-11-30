"""Summarize operating-system CPU, run-queue and GPU observations from the task interval."""
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import median

from round11_host import save


def load_diagnostics(directory):
    clock = json.loads((directory/'task_clock.json').read_text())
    before = json.loads((directory/'ros_topics_before.json').read_text())
    rows = []
    if (directory/'host_load.jsonl').is_file():
        with (directory/'host_load.jsonl').open() as stream:
            rows = [json.loads(line) for line in stream]
    begin = clock.get('arm_wall_ns') or before['wall_ns']
    end = begin + round(clock['elapsed_wall_s']*1e9)
    rows = [r for r in rows if begin <= r['wall_ns'] <= end]
    if len(rows)<2:
        return dict(intervals=0,source='No two in-window /proc samples; pre-window host census remains available.')
    roles = defaultdict(list)
    threads = defaultdict(list)
    active_cpu = []
    owned_cpu = []
    graphics = []
    for previous,current in zip(rows,rows[1:]):
        dt = (current['monotonic_ns']-previous['monotonic_ns'])*1e-9
        if dt <= 0:
            continue
        a,b = previous['host_cpu'],current['host_cpu']
        active_cpu.append(sum(b[k]-a[k] for k in b if k not in ('idle','iowait','guest','guest_nice'))/dt)
        graphics.append(float(current['gpu'].split(',')[0]))
        counts=Counter()
        old={v['pid']:v for v in previous['nodes']}
        for v in current['nodes']:
            p=old.get(v['pid'])
            if p is None:
                continue
            counts[v['role']]+=(v['user_system_s']-p['user_system_s'])/dt
            if 'thread_load' not in v:
                continue
            earlier = {s['id']:s for s in p['thread_load']}
            for selected in v['thread_load']:
                prior=earlier.get(selected['id'])
                if prior is not None:
                    value=((selected['cpu_s']-prior['cpu_s'])/dt,
                           (selected['runqueue_s']-prior['runqueue_s'])/dt,
                            selected.get('wait_channel'))
                    threads[(v['pid'],selected['id'])].append(value)
        owned_cpu.append(sum(counts.values()))
        for name,count in counts.items():
            roles[name].append(count)
    per_thread=[]
    for pair,data in threads.items():
        cpu=median(v[0] for v in data);wait=median(v[1] for v in data)
        per_thread.append(dict(process=pair[0],thread=pair[1],cpu_seconds_per_second=cpu,
             runqueue_seconds_per_second=wait,off_cpu_unresolved_seconds_per_second=median(max(0,1-v[0]-v[1]) for v in data),
             wait_channels=dict(Counter(v[2] for v in data if v[2] is not None))))
    return dict(intervals=len(rows)-1,first_sample_wall_ns=rows[0]['wall_ns'],last_sample_wall_ns=rows[-1]['wall_ns'],
         median_host_busy_cpu_cores=median(active_cpu),median_own_busy_cpu_cores=median(owned_cpu),
         gpu_use_percent_min_median_max=[min(graphics),median(graphics),max(graphics)],
         median_cpu_cores_by_role=dict(sorted(((k,median(s)) for k,s in roles.items()),key=lambda v:-v[1])),
         top_gazebo_threads=sorted(per_thread,key=lambda t:-t['cpu_seconds_per_second'])[:8],
         interpretation='Process CPU time and kernel schedstat run-queue time. The residual includes blocking, scheduler sleep, synchronization and I/O. Periodic samples do not identify the duration of each ODE internal sleep.')


def summarize(root):
    out={}
    for d in sorted((root/'layers').glob('layer4_*')):
        if (d/'task_clock.json').is_file():
            out[d.name]=load_diagnostics(d)
    save(root/'process_load.json',out)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('round11_a_root',type=Path)
    summarize(p.parse_args().round11_a_root)

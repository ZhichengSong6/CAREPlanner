"""Sample only simulation and planner process CPU consumption."""
import argparse
import json
from pathlib import Path
import time

import psutil

ROLES=('gzserver','tof_fusion_self_filter_node','confidence_map_node',
       'valid_ray_node.py','local_sparse_scp_planner_node',
       'vbc_deadline_waypoint_rolling_node.py','vbc_blocker_aware_acquisition_node.py')


def sample(output,seconds):
    known={}
    with output.open('x',buffering=1) as f:
        start=time.monotonic()
        while time.monotonic()-start<seconds:
            for process in psutil.process_iter(['pid','name','cmdline']):
                try:
                    args=[Path(v).name for v in process.info['cmdline'] or []]
                    role=next((r for r in ROLES if r in args or process.info['name']==r),None)
                    if role is None:continue
                    if process.pid not in known:
                        known[process.pid]=process
                        process.cpu_percent()
                        continue
                    row=dict(wall_ns=time.time_ns(),pid=process.pid,role=role,
                             cpu_percent=known[process.pid].cpu_percent(),threads=process.num_threads(),
                             rss_bytes=process.memory_info().rss)
                    f.write(json.dumps(row)+'\n')
                except (psutil.AccessDenied,psutil.NoSuchProcess):continue
            time.sleep(1.)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('output',type=Path);cli.add_argument('--seconds',type=float,default=180.)
    args=cli.parse_args();sample(args.output,args.seconds)

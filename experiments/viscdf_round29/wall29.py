"""Native-start-to-cleanup and arm-to-arrival wall times from recorded clocks."""
import csv
import numpy as np
from round26_common import *

def run(tag):
    folder=OUT/'windows'/tag;result=json.loads((folder/'result.json').read_text());returned=json.loads((folder/'launch_return.json').read_text())
    start=next(json.loads(l)for l in(OUT/'windows/starts.jsonl').read_text().splitlines()if json.loads(l)['tag']==tag)
    clock=result['clock'];lo=int(clock['arm_clock_ns']);target=None
    if result['reached']:target=lo+int(round(result['arrival_sim_s']*1e9))
    pairs={int(r['clock_ns']):int(r['monotonic_ns'])for r in csv.DictReader((OUT/'windows/timing'/tag/'clock_pairs.csv').open())}
    for r in clock.get('cutoff_bracket',[]):pairs.setdefault(int(r[0]),int(r[1]))
    points=np.asarray(sorted(pairs.items()),np.int64);arrival=None
    arm=[json.loads(l)for l in(folder/'arm_events.jsonl').read_text().splitlines()if json.loads(l)['event']=='arm_emitted']
    if len(arm)!=1:raise RuntimeError('Wall timing requires one actual arm')
    if target is not None:
        if target<points[0,0]or target>points[-1,0]:raise RuntimeError('Arrival clock lacks actual enclosing wall samples')
        base_sim=int(points[0,0]);base_wall=int(points[0,1])
        arrival=base_wall+float(np.interp(target-base_sim,(points[:,0]-base_sim).astype(float),(points[:,1]-base_wall).astype(float)))
    native_s=(returned['wall_ns']-start['wall_ns'])/1e9;travel=None if arrival is None else(arrival-arm[0]['monotonic_ns'])/1e9
    if native_s<0 or(travel is not None and travel<0):raise RuntimeError('Negative measured wall interval')
    r=dict(tag=tag,start_wall_ns=start['wall_ns'],native_return_wall_ns=returned['wall_ns'],startup_to_cleanup_wall_s=native_s,arm_to_arrival_wall_s=travel,
        scope='Start-attempt registration immediately before native startup through cleaned-up native return. Includes simulator/node startup and teardown; excludes offline precheck, private-tree staging, scoring and compression. Arrival uses enclosing recorded monotonic/ROS clock pairs at the native success time, less the actual arm producer monotonic time. Unreached arm-to-arrival stays null.',
        primary_timing='simulation time; wall time supplementary')
    save(folder/'WALL.json',r);print('WALL',tag,native_s,travel,flush=True);return r
if __name__=='__main__':run(__import__('sys').argv[1])

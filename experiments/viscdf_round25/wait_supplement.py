"""Read-only late-wait and actual PIQP-status counters, not attempt outcomes."""
import re
import numpy as np
from round25_common import *

def run():
    rows=[]
    for row in json.loads((OUT/'AW/results_with_grid_transitions.json').read_text())['rows']:
        tag=row['tag'];result=json.loads((R24/'windows'/tag/'result.json').read_text());lo=result['clock']['arm_clock_ns'];hi=result['clock']['cutoff_ros_ns']
        raw=Path(result['raw_run_directory']);log=raw.parents[3]/'logs/c5_5_vbc_gcdf_regime'/raw.parent.name/'run/controlled.log'
        phy=np.memmap(R24/'windows'/tag/'physics.bin',dtype=[('ns','<i8'),('state','<f8',(28,)),('contacts','<u4')],mode='r')
        records=[]
        for status in re.finditer(r'\[(?:INFO|WARN|ERROR|DEBUG)\] \[[^,\]]+, ([0-9.]+)\]: \[LocalSparseSCPPlanner\] sparse PIQP solve returned status=(\S+)',log.read_text(errors='replace')):
            ns=round(float(status[1])*1e9)
            if not lo<=ns<=hi:continue
            at=np.searchsorted(phy['ns'],ns,side='right')-1
            records.append(dict(sim_ns=ns,status=status[2],during_wait=bool(at>=0 and np.max(abs(phy['state'][at,7:14]))<=.01)))
        late={}
        for delay in(3,30):
            events=[e for e in row['grid_transition_events']if e['publication_ns']>=lo+delay*1_000_000_000]
            late[str(delay)]=dict(UNKNOWN_to_FREE_transitions=sum(len(e['cells'])for e in events),distinct_cells=len(set(c for e in events for c in e['cells'])))
        rows.append(dict(tag=tag,actual_PIQP_status_rows=len(records),actual_PIQP_solved_rows=sum(r['status']=='solved'for r in records),
            actual_PIQP_status_rows_during_wait=sum(r['during_wait']for r in records),records=records,
            waiting_published_grid_transitions_after_seconds=late,controlled_log_sha256=sha(log),
            interpretation='QP subiterations, SCP attempts and selector refusals are distinct. Late grid transitions exclude startup interval; these are publication observations, not individual sensor-write causal claims.'))
        del phy
    save(OUT/'AW/late_wait_and_PIQP_status.json',dict(rows=rows,original_AW_sha256=sha(OUT/'AW/results_with_grid_transitions.json'),original_records_unchanged=True))
    for r in rows:print(r['tag'],r['actual_PIQP_solved_rows'],r['waiting_published_grid_transitions_after_seconds'],flush=True)

if __name__=='__main__':run()

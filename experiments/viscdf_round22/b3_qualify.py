"""Seal B3 evidence separately from the immutable table and print comparison."""
import json
import numpy as np
from common import OUT, STUDY, sha, save


def run():
    file=OUT/'B3/brake_table_B3.json';digest=sha(file);table=json.loads(file.read_text())
    sources=[OUT/'B3/validation2/assessment.json',OUT/'B3/near_zero2/assessment.json',OUT/'B3/retrospective.json']
    reports=[json.loads(p.read_text()) for p in sources]
    if not all(r['passed'] and r['table_sha256']==digest for r in reports):raise RuntimeError('Incomplete final B3 evidence')
    links=list(table['links']);features=[json.loads(p.read_text()) for p in (OUT/'B3/features/B3_validation2').glob('*.json')]
    roles=sorted({c['source'] for f in features for c in f['role_cells']})
    save(OUT/'B3/qualification.json',dict(passed=True,table_sha256=digest,calibration_trials=308,
        independent_trials=reports[0]['trials'],upper20_trials=reports[0]['upper20_trials'],
        near_zero_trials=reports[1]['trials'],retrospective_trials=reports[2]['trials'],
        links=links,roles=roles,correction_used=1,
        evidence={str(p):sha(p) for p in sources},
        approves_task_windows=False,remaining_gates=['S2','S3','S4','switch_replay','disk']))
    oldfiles={'B0':STUDY/'612_round9/i1/g2_measured_brake_envelope.json','B2':STUDY/'612_round20/r2/brake_start_envelope.json'}
    assert sha(oldfiles['B0']).startswith('fb9fc5df') and sha(oldfiles['B2']).startswith('28114faa')
    tables={'B3':table};tables.update({name:json.loads(p.read_text()) for name,p in oldfiles.items()})
    rows=[]
    for link in links:
        for speed in (0.,.1,.2,.5,1.,2.):
            row=dict(link=link,speed_mps=speed)
            for name,t in tables.items():
                nodes=t.get('speed_upper_mps',t.get('speed_edges_mps'))
                if nodes is None:raise RuntimeError('Unknown comparison table bins')
                b=int(np.searchsorted(nodes,speed));l=t['links'][link]
                row[name+'_r_mm']=None if b>=len(l['r_m']) or l['r_m'][b] is None else 1000*l['r_m'][b]
            rows.append(row)
    save(OUT/'B3/r_comparison.json',dict(table_sha256=digest,old_sources={n:dict(path=str(p),sha256=sha(p)) for n,p in oldfiles.items()},rows=rows))
    print('B3 qualified',digest,'roles',len(roles),'comparison rows',len(rows),flush=True)


if __name__=='__main__':run()

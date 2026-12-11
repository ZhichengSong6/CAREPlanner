"""Compare candidate gains, visibility witnesses and logged route ordering on v13 packets."""
import collections
import io
import json
import os
import sys
import time
import zipfile

import numpy as np

from common33 import HERE, OUT, ROOT, STUDY, TMP, read, save, sha
from cube_inputs32 import source_world
from etp_batch_gain import bulk_labels, native_bulk_labels

V13 = ROOT/'.runtime_tmp/viscdf_round28/EtP/v13/tree/src/care_visibility_cdf/scripts'
R29 = STUDY/'viscdf_round29'


def per_window(oracle, gain_cls, packet, method=bulk_labels):
    tag=packet.stem
    world=source_world(R29,tag)
    gain=gain_cls(oracle,world['world'])
    stats=collections.Counter()
    decisions=[]
    with zipfile.ZipFile(packet) as z:
        log=[json.loads(line) for line in z.read('window/viscdf_audit/etp_decisions.jsonl').splitlines()]
        for d in log:
            batches=d.get('candidate_batches',())
            if not batches:
                continue
            sequence=d['sequence']
            identifier=f'window/viscdf_audit/etp_snapshot_{sequence}.npz'
            if identifier not in z.namelist():
                stats['missing_snapshots']+=1
                continue
            with np.load(io.BytesIO(z.read(identifier))) as data:
                unknown=data['unknown']
                if 'map_identity' in data:
                    identity=str(data['map_identity'].item())
                    if isinstance(d.get('map_identity'),str) and d['map_identity']!=identity:
                        raise RuntimeError('Map identity differs')
            elapsed=0.
            old_elapsed=0.
            for batch in batches:
                expected=batch['candidates']
                if not expected:
                    continue
                poses=np.array([c['q'] for c in expected])
                began=time.perf_counter()
                labels=method(gain,poses,unknown)
                elapsed+=time.perf_counter()-began
                old_start=time.perf_counter()
                for i,c in enumerate(expected):
                    old=gain.labels(poses[i],unknown)
                    stats['candidates']+=1
                    stats['label_mismatches']+=int(not np.array_equal(old,labels[i]))
                    value=int(labels[i].any(axis=1).sum())
                    f=c['filter']
                    if f['accepted']:
                        stats['accepted']+=1
                        p=np.asarray(f['witness'])
                        j=np.flatnonzero(np.all(unknown==p,axis=1))
                        if value!=c['G'] or len(j)!=1 or not labels[i,j[0],f['sensor']]:
                            stats['recorded_gain_or_witness_mismatch']+=1
                    elif 'O3_gain' in f and f['O3_gain']!=value:
                        stats['recorded_gain_or_witness_mismatch']+=1
                old_elapsed+=time.perf_counter()-old_start
                eligible=[(-c['score'],c['index']) for c in expected if c['G']>0]
                attempt=d.get('route_attempts',())
                if eligible and [c['candidate_index'] for c in attempt] != [
                        i for _,i in sorted(eligible)[:len(attempt)]]:
                    stats['recorded_route_order_mismatch']+=1
            decisions.append(dict(sequence=sequence,scalar_gain_wall_s=old_elapsed,batched_gain_wall_s=elapsed,
                                  recorded_total_decision_wall_s=d.get('wall_s')))
    return dict(tag=tag,statistics=stats,decisions=decisions)


def run(native=False):
    os.environ['CARE_ETP_NATIVE_CACHE']=str(TMP/'etp_replay')
    sys.path.insert(0,str(V13))
    import etp_geometry_oracle
    from etp_oracle_gain import OracleGain
    if native:
        overlay=TMP/'EtP14_gain_overlay'
        etp_geometry_oracle.__file__=str(overlay/'etp_geometry_oracle.py')
    oracle=etp_geometry_oracle.Oracle()
    method=native_bulk_labels if native else bulk_labels
    section=OUT/'ETP'/('native' if native else 'vectorized')
    results=[]
    sets=sorted((R29/'paper_windows').rglob('c639eg*.zip'))
    for path in sets:
        target=section/'replay_windows'/(path.stem+'.json')
        if target.exists():
            result=read(target)
        else:
            result=per_window(oracle,OracleGain,path,method)
            save(target,result)
        results.append(result)
        print('ETP_GAIN_REPLAY',len(results),len(sets),result['statistics'],flush=True)
    counts=collections.Counter()
    for r in results:
        counts.update(r['statistics'])
    d=[v for w in results for v in w['decisions']]
    timing={key:np.percentile([r[key] for r in d],[50,99,100]).tolist()
            for key in ('batched_gain_wall_s','scalar_gain_wall_s') if d}
    passed=bool(d) and all(counts[k]==0 for k in ('label_mismatches','recorded_gain_or_witness_mismatch',
                 'recorded_route_order_mismatch','missing_snapshots'))
    save(section/'replay.json',dict(windows=len(sets),complete_logged_decisions=len(d),
        counts=counts,timing_seconds_p50_p99_max=timing,passed=passed,
        scalar_oracle_sha256=sha(V13/'etp_oracle_gain.py'),
        gain_source_sha256=sha(HERE/'etp_batch_gain.py'),
        gain_kernel_sha256=sha(overlay/'etp_mesh.cpp') if native else None,
        scope='Replay of completed logged candidate batches; existing native receipts reused, no simulated replacement signoff.'))
    print('ETP_GAIN_REPLAY_COMPLETE',len(d),passed,flush=True)


if __name__=='__main__':
    run(native="--native" in sys.argv)

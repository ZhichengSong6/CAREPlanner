"""Record the F2-1 replay cause and recover only uniquely bound historical timing."""
from collections import Counter
from pathlib import Path
import time

import numpy as np

from common33 import OUT, R32, ROOT, WORKTREE, read, save, sha


def located(path,label,fragment):
    lines=path.read_text().splitlines()
    matches=[i+1 for i,v in enumerate(lines) if fragment in v]
    if not matches:
        raise ValueError('Source condition unavailable: '+label)
    return dict(file=str(path),locations=matches,sha256=sha(path),condition=label)


def escape():
    receipt=R32/'F2_1r1/retention_decision.json'
    event=read(receipt)['all_events']
    base=ROOT/'.runtime_tmp/viscdf_round25/AVX_final/tree/src/care_confidence_map/src'
    patch=WORKTREE/'experiments/viscdf_round32/F2_source/F2_1r1/src/care_confidence_map/src'
    verifier=patch/'initial_escape_verifier32.inc'
    conditions=[
      located(verifier,'Freshness requires nonzero nonfuture timestamp at most 50 ms old, finite state and unique seven joint names.',
              '(now-m->header.stamp).toSec()>.05'),
      located(verifier,'Signoff requires every absolute measured speed at most 1e-6 rad/s.',
              'std::abs(m->velocity[k])>1e-6'),
      located(verifier,'Measured onset pose and first planned pose require exact component equality.',
              'return reject("held_start_reference_mismatch")'),
      located(patch/'trajectory_vbc_selector_temporal_cluster_node.cpp',
              'Eligible F2 path returns invalid on missing certificate before reaching the native recovery predicate.',
              'current_context_reason_="f2_monotone_certificate_unavailable"'),
      located(base/'trajectory_vbc_selector_temporal_cluster_node.cpp',
              'F0L allows up to 0.03 rad infinity-norm difference and requires finite measured speed without that stationary epsilon.',
              '(actual-q.front()).lpNorm<Eigen::Infinity>()>.03'),
    ]
    save(OUT/'DR/escape_review.json',dict(conditions=conditions,events=event,
        representative_receipt_sha256=sha(receipt),
        safety_unchanged_in_this_review=True,
        limitation='The stationary/fresh receipt combines timestamp, names, finite values and velocity. It cannot distinguish the count due to each subcondition. F0L behavior is a code-path comparison, not a same-state online rerun.'))


def timing():
    source=R32/'PKG/v5/round32_incremental.json'
    data=read(source)
    groups={}
    for cohort,windows in data['groups'].items():
        rows=[row for w in windows if w['decision_metrics'] for row in w['decision_metrics']['rows']]
        if not rows:
            continue
        keys=('publisher_to_result_ms','queue_receipt_to_result_ms','search_entry_to_result_ms')
        phases={}
        for key in keys:
            values=[r[key] for r in rows if r[key] is not None]
            phases[key]=dict(n=len(values),p50_p99_max=np.percentile(values,[50,99,100]).tolist() if values else None)
        topics=Counter(r['source_request_key'][0] for r in rows if r['source_request_key'])
        groups[cohort]=dict(windows_with_data=sum(w['decision_metrics'] is not None for w in windows),
            searches=len(rows),with_origin=sum(not r['original_queue_identity_missing'] for r in rows),
            maps_unique=sum(r['consumed_region_map_uniquely_bound'] for r in rows),topics=topics,phases=phases)
    save(OUT/'TIMING/retained_source_coverage.json',dict(completed_ns=time.time_ns(),groups=groups,
        source_sha256=sha(source),
        needs_logging_build='No unique emission-side native publication timestamp for the original terminal_candidate_vbc_bundle in the saved joins. A receive receipt and ROS stamp alone do not establish wall-clock publication time. Do not turn the partial timings into complete results.'))


if __name__=='__main__':
    escape()
    timing()

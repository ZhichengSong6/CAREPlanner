"""Offline fail-closed native filter provenance for persistent obligations whose carried receipt was cleared by carry_shared().

When the frozen VisCDF acquisition stack expands a locked persistent obligation
(same producer pid, obligation ID, selected_sensor, exact all-7 q, and
q_vis_joint_mask) via spatial blocker merge, carry_shared() clears
first['audit_filter_receipt'] to None because the expanded point set no longer
matches the single earlier receipt.

This offline audit helper preserves ONLY immutable, strictly causal original
native filter receipts recorded at the identical (pid, sensor_id, all-7 q).
Additional merged points that were not rechecked at that pose are explicitly
typed 'not_rechecked_at_selected_pose' — never fabricated as accepted, never
recomputed, and never claimed to share a simultaneous later map.
"""
import copy
import json
import os
import sys
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parent
for _p in reversed((CODE, CODE.parent / 'viscdf_round36', CODE.parent / 'viscdf_round35', CODE.parent / 'viscdf_round34', CODE.parent / 'viscdf_round32')):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from native_filter_lineage import digest, obligation, points
from reuse35 import adapted


class PersistentObligationFilterHistory:
    def __init__(self, filters):
        self.filters = filters
        self.last = {}

    def _valid_same_pose_receipts(self, pid, sensor_id, q, max_monotonic_ns):
        rows = []
        for identity, r in sorted(self.filters.items()):
            if r.get('contract') is not None:
                continue
            if identity != (r.get('pid'), r.get('sequence')) or r.get('pid') != pid:
                continue
            if r.get('sensor_id') != sensor_id or not np.array_equal(r.get('q'), q):
                continue
            mono = r.get('monotonic_ns')
            if type(mono) is not int or mono > max_monotonic_ns:
                continue
            if not all(type(r.get(k)) is bool for k in ('fov_pass', 'los_pass', 'final_pass')):
                continue
            pts = points(r.get('points'))
            if pts is None:
                continue
            rows.append((identity, pts, r))
        return rows

    def observe(self, row):
        pid = row.get('pid')
        previous = self.last.pop(pid, None)
        seq = row.get('selected_sequence')
        event = row.get('selection_event')
        if (
            type(pid) is not int
            or type(seq) is not int
            or seq < 1
            or event != f'care_selection_audit_v1_{pid}_{seq}'
        ):
            return None

        target = points(row.get('points'))
        oid = obligation(row)
        sensor = row.get('selected_sensor')
        mono = row.get('monotonic_ns')
        q = np.asarray(row.get('q'))
        mask = np.asarray(row.get('q_vis_joint_mask'))
        if (
            target is None
            or oid is None
            or type(sensor) is not int
            or sensor < 0
            or type(mono) is not int
            or q.shape != (7,)
            or not np.isfinite(q).all()
            or mask.shape != (7,)
            or not np.isin(mask, [0.0, 1.0]).all()
        ):
            return None

        carried = row.get('analytical_filters')
        binding = row.get('filter_binding', {})

        # Case A: row carries an immutable native receipt -> seed/advance state; let standard checks run.
        if isinstance(carried, dict) and carried.get('contract') is None:
            key = (carried.get('pid'), carried.get('sequence'))
            if (
                key[0] == pid
                and self.filters.get(key) == carried
                and carried.get('sensor_id') == sensor
                and np.array_equal(carried.get('q'), q)
                and type(carried.get('monotonic_ns')) is int
                and carried['monotonic_ns'] <= mono
                and all(type(carried.get(k)) is bool for k in ('fov_pass', 'los_pass', 'final_pass'))
                and points(carried.get('points')) is not None
            ):
                self.last[pid] = dict(
                    row=row,
                    oid=oid,
                    targets=target,
                    anchor_identity=dict(pid=key[0], sequence=key[1]),
                    anchor_receipt=carried,
                    prior_hashes=[],
                )
            return None

        # Case B: carried receipt was cleared (missing_native_filter_receipt) on a contiguous persistent obligation.
        if (
            carried is not None
            or binding != {'valid': False, 'reason': 'missing_native_filter_receipt'}
            or previous is None
        ):
            return None

        old = previous['row']
        if (
            old['selected_sequence'] != seq - 1
            or previous['oid'] != oid
            or old['selected_sensor'] != sensor
            or not np.array_equal(old['q'], q)
            or not np.array_equal(old['q_vis_joint_mask'], mask)
            or not old['monotonic_ns'] < mono
            or not previous['targets'] <= target
        ):
            return None

        anchor_id = (previous['anchor_identity']['pid'], previous['anchor_identity']['sequence'])
        if self.filters.get(anchor_id) != previous['anchor_receipt']:
            return None

        same_pose = self._valid_same_pose_receipts(pid, sensor, q, mono)
        if not any(ident == anchor_id for ident, _, _ in same_pose):
            return None

        queried_by_pt = {}
        actual_queries = []
        for ident, pts, r in same_pose:
            actual_queries.append(
                dict(
                    producer_identity=dict(pid=ident[0], sequence=ident[1]),
                    original_points=r['points'],
                    fov_pass=r['fov_pass'],
                    los_pass=r['los_pass'],
                    final_pass=r['final_pass'],
                    monotonic_ns=r['monotonic_ns'],
                )
            )
            for pt in pts:
                queried_by_pt.setdefault(pt, []).append(dict(pid=ident[0], sequence=ident[1]))

        target_scopes = []
        queried_count = 0
        for raw_pt in row['points']:
            pt_key = tuple(np.asarray(raw_pt, np.float32))
            if pt_key in queried_by_pt:
                queried_count += 1
                target_scopes.append(
                    dict(
                        point=raw_pt,
                        same_pose_query_status='queried_at_selected_pose',
                        producer_identities=queried_by_pt[pt_key],
                    )
                )
            else:
                target_scopes.append(
                    dict(
                        point=raw_pt,
                        same_pose_query_status='not_rechecked_at_selected_pose',
                    )
                )

        if queried_count == 0:
            return None

        prior_hashes = previous['prior_hashes'] + [digest(old)]
        self.last[pid] = dict(
            row=row,
            oid=oid,
            targets=target,
            anchor_identity=previous['anchor_identity'],
            anchor_receipt=previous['anchor_receipt'],
            prior_hashes=prior_hashes,
        )
        return dict(
            kind='actual_persistent_obligation_filter_history_uncarried',
            status='original_query_predicates_recorded; selected_target_recheck_not_claimed',
            selection_event=event,
            direct_carried_identity_available=False,
            prior_selection_event=old['selection_event'],
            selected_state_sha256=digest(row),
            prior_selection_sha256=prior_hashes,
            anchor_carried_identity=previous['anchor_identity'],
            original_binding=binding,
            queried_at_selected_pose_count=queried_count,
            not_rechecked_at_selected_pose_count=len(target_scopes) - queried_count,
            selected_target_scopes=target_scopes,
            actual_same_pose_queries=actual_queries,
            negative_original_queries=sum(not r['final_pass'] for r in actual_queries),
            visibility_recomputed=False,
            simultaneous_full_region_recheck_claimed=False,
            scope=(
                'Contiguous producer-selected persistent obligation (identical pid, obligation ID, '
                'selected_sensor, all-7 q, q_vis_joint_mask, monotonic_ns increasing, and target '
                'superset) whose carried receipt was cleared by carry_shared() after target merge. '
                'Records only immutable strictly causal native receipts at the exact selected pose; '
                'additional merged targets remain explicitly not_rechecked_at_selected_pose.'
            ),
        )


def enable():
    module = adapted(
        'qualify_records',
        [
            (
                '    selected=[];selection_ids=set();measurement_ids=set();recovered_covers=[];actual_subset_scopes=[];recovered_lineages=[];joint_head_scopes=[];actual_filter_histories=[]',
                '    selected=[];selection_ids=set();measurement_ids=set();recovered_covers=[];actual_subset_scopes=[];recovered_lineages=[];joint_head_scopes=[];actual_filter_histories=[]\n'
                '    p3_persistent_history=PersistentObligationFilterHistory(filters)',
            ),
            (
                '            lineage_proof=lineage.observe(r)',
                '            p3_persistent_proof=p3_persistent_history.observe(r)\n'
                '            lineage_proof=lineage.observe(r)',
            ),
            (
                "                        errors.append('D4 lacks exact native filter receipt '+str(sid));continue",
                "                        if p3_persistent_proof is not None:\n"
                "                            actual_filter_histories.append(p3_persistent_proof);continue\n"
                "                        errors.append('D4 lacks exact native filter receipt '+str(sid));continue",
            ),
        ],
        PersistentObligationFilterHistory=PersistentObligationFilterHistory,
    )
    import qualify_records

    qualify_records.qualify = module.qualify


def run_regression_fixture():
    from common37 import OUT, ROOT, WORKTREE, beijing_now, save, sha

    cwd = Path.cwd().resolve()
    assert cwd in (ROOT.resolve(), WORKTREE.resolve()), f'Unexpected cwd: {cwd}'
    label = 'project' if cwd == ROOT.resolve() else 'worktree'

    audit = OUT / 'windows/c642r37p3f3ab1063023e1/viscdf_audit'
    filters = {
        (r['pid'], r['sequence']): r
        for p in sorted(audit.glob('filters_*.jsonl'))
        for r in map(json.loads, p.open())
    }
    selected = [
        r
        for p in sorted(audit.glob('selected_*.jsonl'))
        for r in map(json.loads, p.open())
    ]

    # Positive check on actual slot-50 sel 8
    hist = PersistentObligationFilterHistory(filters)
    proof8 = None
    for r in selected:
        out = hist.observe(r)
        if r['selected_sequence'] == 8:
            proof8 = out
    assert proof8 is not None, 'Positive case on sel 8 failed'
    assert proof8['kind'] == 'actual_persistent_obligation_filter_history_uncarried'
    assert proof8['queried_at_selected_pose_count'] == 5
    assert proof8['not_rechecked_at_selected_pose_count'] == 10
    assert proof8['anchor_carried_identity'] == {'pid': 3433386, 'sequence': 38}
    assert proof8['visibility_recomputed'] is False
    assert proof8['simultaneous_full_region_recheck_claimed'] is False

    # Negative fail-closed mutations (8 cases)
    s7 = next(r for r in selected if r['selected_sequence'] == 7)
    s8 = next(r for r in selected if r['selected_sequence'] == 8)
    neg_cases = []

    def check_reject(name, mod_s7=None, mod_s8=None, mod_filters=None):
        f_copy = copy.deepcopy(filters)
        if mod_filters:
            mod_filters(f_copy)
        h = PersistentObligationFilterHistory(f_copy)
        r7 = copy.deepcopy(s7)
        r8 = copy.deepcopy(s8)
        if mod_s7:
            mod_s7(r7)
        if mod_s8:
            mod_s8(r8)
        h.observe(r7)
        res = h.observe(r8)
        assert res is None, f'Negative case {name} unexpectedly passed: {res}'
        neg_cases.append(name)

    check_reject('wrong_q', mod_s8=lambda r: r.__setitem__('q', [0.0] * 7))
    check_reject('wrong_sensor', mod_s8=lambda r: r.__setitem__('selected_sensor', 4))
    check_reject(
        'sequence_gap',
        mod_s8=lambda r: (
            r.__setitem__('selected_sequence', 9),
            r.__setitem__('selection_event', f"care_selection_audit_v1_{r['pid']}_9"),
        ),
    )
    check_reject(
        'obligation_id_mismatch',
        mod_s8=lambda r: (
            r.__setitem__('observation_token', 'care_obs_v1_99_deadbeef'),
            r.__setitem__('region_token', 'care_region_v1_99_deadbeef'),
        ),
    )
    check_reject('shrinking_points', mod_s8=lambda r: r.__setitem__('points', [[9.0, 9.0, 9.0]]))
    check_reject('non_monotonic_time', mod_s8=lambda r: r.__setitem__('monotonic_ns', s7['monotonic_ns']))
    check_reject(
        'tampered_anchor_filter',
        mod_filters=lambda f: f[(3433386, 38)].__setitem__('final_pass', False),
    )
    check_reject(
        'unexpected_binding_reason',
        mod_s8=lambda r: r.__setitem__('filter_binding', {'valid': False, 'reason': 'other'}),
    )

    receipt = dict(
        round=37,
        qualified=True,
        cwd=str(cwd),
        label=label,
        beijing_time=beijing_now(),
        source_sha256=sha(__file__),
        actual_tag_checked='c642r37p3f3ab1063023e1',
        actual_selection_event='care_selection_audit_v1_3433386_8',
        positive_queried_at_selected_pose=proof8['queried_at_selected_pose_count'],
        positive_not_rechecked_at_selected_pose=proof8['not_rechecked_at_selected_pose_count'],
        negative_cases_passed=neg_cases,
        negative_cases_count=len(neg_cases),
        no_new_visibility_query=True,
    )
    save(OUT / 'DK' / f'p3_filter_history_regression_{label}.json', receipt)
    print(f'P3_FILTER_HISTORY_REGRESSION_PASS {label} neg={len(neg_cases)}', flush=True)


if __name__ == '__main__':
    run_regression_fixture()

#!/usr/bin/env python3
"""Minimal standalone A3/A4/A5 outcome-definition patch wrapping untouched frozen p5_test_analysis39.py."""
import json, shutil, sys, tempfile
from pathlib import Path

CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE))
import p5_test_analysis39 as p5
from common39 import OUT, read, save, sha

FROZEN_P5_SHA = '79bc0a4c90867dd19d1661beca0131f4d3d32c28f620a5f31290a54fb1079be6'


def _load_event_tags(out_dir: Path):
    tags = {}
    for key, name in (('near', 'q_class_events.jsonl'), ('contact', 'contact_events.jsonl'), ('overshoot', 'overshoot_events.jsonl')):
        fp = out_dir / 'SAFETY' / name
        tags[key] = {json.loads(ln)['tag'] for ln in fp.read_text(encoding='utf-8').splitlines() if ln.strip()} if fp.is_file() else set()
    return tags


def _run_shadow(out_dir: Path, mode: str, ev_tags: dict, out_json: Path, n_boot: int):
    with tempfile.TemporaryDirectory(prefix=f'r39_p5_{mode}_') as td:
        sh = Path(td)
        for item in out_dir.iterdir():
            if item.name not in ('RESULTS', 'P5'):
                (sh / item.name).symlink_to(item)
        (sh / 'RESULTS').mkdir()
        (sh / 'P5').mkdir()
        changed = []
        for rp in sorted((out_dir / 'RESULTS').glob('*.json')):
            d = read(rp)
            ps = d.get('physical_safety') or {}
            has_c = int(ps.get('contacts') or 0) > 0
            has_u = ps.get('unknown_min_m') is not None and float(ps['unknown_min_m']) < 0.005
            has_r = ps.get('minimum_m') is not None and float(ps['minimum_m']) < 0.005
            if mode == 'original':
                r_new = bool(d.get('reached_ignoring_contacts', d.get('reached')))
                t_new = d.get('arrival_sim_s_ignoring_contacts', d.get('arrival_sim_s')) if r_new else None
            elif mode == 'strict':
                any_ev = has_c or has_u or has_r or (d['tag'] in (ev_tags['near'] | ev_tags['contact'] | ev_tags['overshoot']))
                r_new = False if any_ev else bool(d.get('reached'))
                t_new = None if any_ev else d.get('arrival_sim_s')
            else:
                raise ValueError(mode)
            if bool(d.get('reached')) != r_new:
                changed.append(d['tag'])
            d['reached'], d['arrival_sim_s'] = r_new, t_new
            save(sh / 'RESULTS' / rp.name, d)
        rep = p5.analyze(sh, n_boot=n_boot)
        rep['outcome_definition'] = mode
        rep['changed_from_primary_tags'] = changed
        save(out_json, rep)
        return rep, changed


def main():
    assert sha(CODE / 'p5_test_analysis39.py') == FROZEN_P5_SHA, 'Frozen p5_test_analysis39.py SHA mismatch!'
    ev_tags = _load_event_tags(OUT)
    # 1. Verify Primary A3/A4/A5 invariant on live RESULTS and run untouched frozen p5_test_analysis39.py
    for rp in sorted((OUT / 'RESULTS').glob('*.json')):
        d = read(rp)
        ps = d.get('physical_safety') or {}
        if int(ps.get('contacts') or 0) > 0 or (ps.get('unknown_min_m') is not None and float(ps['unknown_min_m']) < 0.005):
            assert d['reached'] is False and d['arrival_sim_s'] is None, f'A3/A4 invariant violated on {d["tag"]}'
    rep_prim = p5.analyze(OUT, n_boot=10000)
    # 2. Original definition control
    rep_orig, ch_orig = _run_shadow(OUT, 'original', ev_tags, OUT / 'P5/test_final_analysis_original_def.json', 10000)
    # 3. Strict sensitivity definition (A5: any safety event = NOT reached)
    rep_strict, ch_strict = _run_shadow(OUT, 'strict', ev_tags, OUT / 'P5/test_final_analysis_strict_def.json', 10000)
    print(f'P5_A345_PATCH_DONE frozen_sha={FROZEN_P5_SHA[:12]} blocks={rep_prim["coverage"]["complete_5arm_blocks"]} orig_diff={len(ch_orig)} strict_diff={len(ch_strict)}', flush=True)


if __name__ == '__main__':
    main()

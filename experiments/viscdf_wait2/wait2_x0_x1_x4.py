#!/usr/bin/env python3
"""WAIT-2 X0/X1/X4 offline analysis (post_unblinding_exploratory / 揭盲后探索性).

Read-only on frozen builds, paper1-test-final, and Round 39 records.
Outputs JSON + summary artifacts under STUDY/viscdf_wait2/.
"""
from __future__ import annotations

import concurrent.futures
import json
import math
import os
import re
import statistics
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

STUDY = Path(
    "/home/zhicheng/Project/CAREPlanner/outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff"
)
R39_ZIP_DIR = STUDY / "viscdf_round39" / "paper_windows" / "round39"
R39_RAW_DIR = STUDY / "viscdf_round39" / "windows"
WAIT1_JSON = STUDY / "viscdf_wait1" / "per_window_174.json"
DEMO_SC27_DIR = STUDY / "viscdf_vis1" / "V1" / "sim_out" / "windows" / "c642vis1f3ap27023e1"
OUT_DIR = STUDY / "viscdf_wait2"

TARGET_ARMS = {"F3ap": "F3a'", "F0L": "F0L", "Cand-AV-G": "Cand-AV-G"}


def pct(vals: List[float], p: float) -> float:
    if not vals:
        return math.nan
    s = sorted(vals)
    k = (len(s) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return float(s[int(k)])
    return float(s[f] * (c - k) + s[c] * (k - f))


def _read_text_from_source(src: Tuple[str, Path], rel_candidates: List[str]) -> Optional[str]:
    kind, path = src
    if kind == "zip":
        with zipfile.ZipFile(path) as zf:
            names = zf.namelist()
            for cand in rel_candidates:
                for n in names:
                    if n == cand or n.endswith("/" + cand) or n.endswith(cand):
                        return zf.read(n).decode("utf-8", "replace")
        return None
    else:
        for cand in rel_candidates:
            p = path / cand
            if p.is_file():
                return p.read_text("utf-8", "replace")
        # fallback: native_original.zip inside raw dir (members live under run/<name>)
        nz = path / "native_original.zip"
        if nz.is_file():
            with zipfile.ZipFile(nz) as zf:
                names = zf.namelist()
                for cand in rel_candidates:
                    short = cand.replace("native/", "").replace("window/", "")
                    for n in names:
                        if n == cand or n == short or n == f"run/{short}" or n.endswith("/" + short):
                            return zf.read(n).decode("utf-8", "replace")
        return None


def _list_audit_files(src: Tuple[str, Path]) -> Dict[str, str]:
    """Return dict mapping prefix ('queries','filters','selected','target_emissions','backend') -> content."""
    out: Dict[str, str] = {}
    kind, path = src
    if kind == "zip":
        with zipfile.ZipFile(path) as zf:
            for n in zf.namelist():
                if "viscdf_audit/" not in n or not n.endswith(".jsonl"):
                    continue
                base = os.path.basename(n)
                for pref in ("queries_", "filters_", "selected_", "target_emissions_", "backend"):
                    if base.startswith(pref):
                        key = pref.rstrip("_")
                        # Prefer largest if multiple pids exist
                        txt = zf.read(n).decode("utf-8", "replace")
                        if key not in out or len(txt) > len(out[key]):
                            out[key] = txt
    else:
        va = path / "viscdf_audit"
        if va.is_dir():
            for p in sorted(va.glob("*.jsonl")):
                base = p.name
                for pref in ("queries_", "filters_", "selected_", "target_emissions_", "backend"):
                    if base.startswith(pref):
                        key = pref.rstrip("_")
                        txt = p.read_text("utf-8", "replace")
                        if key not in out or len(txt) > len(out[key]):
                            out[key] = txt
    return out


def _parse_kv_csv(txt: Optional[str]) -> List[Tuple[float, Dict[str, str], str]]:
    if not txt:
        return []
    rows = []
    for ln in txt.splitlines()[1:]:
        parts = ln.split(",", 1)
        if len(parts) < 2:
            continue
        try:
            ts = float(parts[0]) / 1e9
        except ValueError:
            continue
        body = parts[1].strip()
        kv = {}
        for tok in body.split():
            if "=" in tok:
                k, v = tok.split("=", 1)
                kv[k] = v
        rows.append((ts, kv, body))
    return rows


def _parse_jsonl(txt: Optional[str]) -> List[Dict[str, Any]]:
    if not txt:
        return []
    out = []
    for ln in txt.splitlines():
        ln = ln.strip()
        if not ln:
            continue
        try:
            out.append(json.loads(ln))
        except Exception:
            continue
    return out


def _extract_regime_intervals(regime_rows: List[Tuple[float, Dict[str, str], str]]) -> List[Dict[str, Any]]:
    intervals = []
    cur_state = None
    t0 = None
    reason0 = ""
    for ts, kv, _ in regime_rows:
        st = kv.get("state", "UNKNOWN")
        if cur_state is None:
            cur_state = st
            t0 = ts
            reason0 = kv.get("reason", "")
        elif st != cur_state:
            intervals.append({"state": cur_state, "t0": t0, "t1": ts, "reason0": reason0})
            cur_state = st
            t0 = ts
            reason0 = kv.get("reason", "")
    if cur_state is not None and regime_rows:
        intervals.append({"state": cur_state, "t0": t0, "t1": regime_rows[-1][0], "reason0": reason0})
    return intervals


def _extract_q_task(src: Tuple[str, Path]) -> Optional[List[float]]:
    txt = _read_text_from_source(src, ["native/case_summary.json", "case_summary.json"])
    if txt:
        try:
            cs = json.loads(txt)
            for k in ("goal_q", "clamped_goal_q", "target_q", "q_goal"):
                if isinstance(cs.get(k), list) and len(cs[k]) == 7:
                    return [float(x) for x in cs[k]]
            if isinstance(cs.get("task"), dict):
                for k in ("goal_q", "clamped_goal_q", "q_goal"):
                    if isinstance(cs["task"].get(k), list) and len(cs["task"][k]) == 7:
                        return [float(x) for x in cs["task"][k]]
        except Exception:
            pass
    txt2 = _read_text_from_source(src, ["window/generated_scene_binding.json", "generated_scene_binding.json"])
    if txt2:
        try:
            gb = json.loads(txt2)
            for k in ("clamped_goal_q", "goal_q", "q_goal"):
                if isinstance(gb.get(k), list) and len(gb[k]) == 7:
                    return [float(x) for x in gb[k]]
            if isinstance(gb.get("goal_gate"), dict) and isinstance(gb["goal_gate"].get("clamped_goal_q"), list):
                return [float(x) for x in gb["goal_gate"]["clamped_goal_q"]]
        except Exception:
            pass
    return None


def _get_window_source(tag: str) -> Optional[Tuple[str, Path]]:
    zp = R39_ZIP_DIR / f"{tag}.zip"
    if zp.is_file():
        return ("zip", zp)
    rp = R39_RAW_DIR / tag
    if rp.is_dir():
        return ("dir", rp)
    return None


def _callsite_tuple(o: Dict[str, Any]) -> Tuple[str, str, int]:
    cs = o.get("callsite") or {}
    return (str(cs.get("file", "")), str(cs.get("function", "")), int(cs.get("line", -1)))


def _segment_calls(
    queries: List[Dict[str, Any]],
    filters: List[Dict[str, Any]],
    selected: List[Dict[str, Any]],
    emissions: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Segment viewpoint-generation calls from viscdf_audit logs with exact callsite boundaries."""
    sel_q = [q for q in queries if q.get("role") == "selection"]
    compat_q = []
    gen_q = []
    for q in sel_q:
        cs = _callsite_tuple(q)
        if cs[1] == "_match_candidate_compatible":
            compat_q.append(q)
        else:
            gen_q.append(q)

    # Group gen_q into discrete viewpoint-generation calls.
    # Start triggers:
    #   1) ('vbc_deadline_waypoint_rolling_impl.py', '_generate_active_set_waypoint', 703) -> primary call
    #   2) ('per_sensor_visibility_runtime.py', 'generate', 1216) when not inside an open primary call -> replacement call
    calls_raw: List[Dict[str, Any]] = []
    cur: Optional[Dict[str, Any]] = None
    for q in gen_q:
        cs = _callsite_tuple(q)
        is_primary_start = (cs[1] == "_generate_active_set_waypoint" and cs[2] == 703)
        is_hybrid_start = (cs[1] == "generate" and cs[2] == 1216)
        is_primary_end = (cs[1] == "_apply_per_sensor_hybrid_impl" and cs[2] == 470)

        if is_primary_start:
            if cur is not None:
                calls_raw.append(cur)
            cur = {"kind": "primary", "queries": [q], "ended_at_470": False}
        elif is_hybrid_start and (cur is None or cur["ended_at_470"] or any(_callsite_tuple(x)[2] == 1216 for x in cur["queries"])):
            if cur is not None:
                calls_raw.append(cur)
            cur = {"kind": "replacement_or_standalone", "queries": [q], "ended_at_470": False}
        else:
            if cur is None:
                cur = {"kind": "orphan", "queries": [q], "ended_at_470": False}
            else:
                cur["queries"].append(q)
            if is_primary_end:
                cur["ended_at_470"] = True
                calls_raw.append(cur)
                cur = None
    if cur is not None:
        calls_raw.append(cur)

    # Attach filters to calls by monotonic_ns window: [call_start_mono, next_call_start_mono)
    # (For a call that ended_at_470, its filters must be <= end_mono; for fallback calls where all branches rejected,
    #  filters can happen slightly after the last neural query and before the next call start.)
    f_sorted = sorted(filters, key=lambda x: x.get("monotonic_ns", 0))
    f_idx = 0
    for idx, c in enumerate(calls_raw):
        qs = c["queries"]
        m0 = qs[0]["monotonic_ns"]
        m_last_q = qs[-1]["monotonic_ns"]
        m_next = calls_raw[idx + 1]["queries"][0]["monotonic_ns"] if idx + 1 < len(calls_raw) else (1 << 62)
        upper = m_last_q if c["ended_at_470"] else min(m_next - 1, m_last_q + 5_000_000_000)
        c_filters = []
        while f_idx < len(f_sorted) and f_sorted[f_idx]["monotonic_ns"] < m0:
            f_idx += 1
        j = f_idx
        while j < len(f_sorted) and f_sorted[j]["monotonic_ns"] <= upper:
            c_filters.append(f_sorted[j])
            j += 1
        f_idx = j
        c["filters"] = c_filters

    # Map filter sequence -> selected entries
    sel_by_fseq: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for s in selected:
        fb = s.get("filter_binding") or {}
        if fb.get("sequence") is not None:
            sel_by_fseq[int(fb["sequence"])].append(s)

    # Map emitted entries by monotonic_ns
    emitted_only = [e for e in emissions if e.get("kind") == "emitted"]

    calls_out = []
    for idx, c in enumerate(calls_raw):
        qs = c["queries"]
        fs = c["filters"]
        start_q = qs[0]
        end_q = qs[-1]
        start_mono = start_q["monotonic_ns"]
        start_ros = start_q["ros_ns"]
        end_mono = end_q["monotonic_ns"]
        end_ros = end_q["ros_ns"]
        if fs and fs[-1]["monotonic_ns"] > end_mono:
            end_mono = fs[-1]["monotonic_ns"]
            end_ros = max(end_ros, fs[-1]["ros_ns"])

        wall_s = max(0.0, (end_mono - start_mono) / 1e9)
        sim_s = max(0.0, (end_ros - start_ros) / 1e9)
        rtf = (sim_s / wall_s) if wall_s > 1e-4 else math.nan
        model_wall_s = sum(q.get("model_ns", 0) for q in qs) / 1e9

        # Sub-phases inside call
        union_qs = [q for q in qs if _callsite_tuple(q)[0] in ("vbc_deadline_waypoint_rolling_impl.py", "vbc_deadline_waypoint_node.py") and _callsite_tuple(q)[2] != 470]
        rank_qs = [q for q in qs if _callsite_tuple(q)[2] == 1216]
        branch_qs = [q for q in qs if _callsite_tuple(q)[2] in (1367, 1369)]
        union_model_s = sum(q.get("model_ns", 0) for q in union_qs) / 1e9
        branch_model_s = sum(q.get("model_ns", 0) for q in (rank_qs + branch_qs)) / 1e9

        # Filter details
        f_seqs = [int(f["sequence"]) for f in fs if "sequence" in f]
        f_accepted = [f for f in fs if f.get("reason") == "accepted"]
        f_rejected = [f for f in fs if f.get("reason") != "accepted"]
        rej_reasons = [str(f.get("reason", "unknown")) for f in f_rejected]

        # Selected match
        matched_selected = []
        for sq in f_seqs:
            if sq in sel_by_fseq:
                matched_selected.extend(sel_by_fseq[sq])
        # Deduplicate matched_selected by monotonic_ns
        seen_sm = set()
        matched_selected_uniq = []
        for s in matched_selected:
            if s["monotonic_ns"] not in seen_sm:
                seen_sm.add(s["monotonic_ns"])
                matched_selected_uniq.append(s)

        # Extract inputs (points & q_seed)
        inp = start_q.get("inputs_p_then_q") or []
        points_xyz = [[float(row[0]), float(row[1]), float(row[2])] for row in inp if len(row) >= 10]
        q_seed = [float(x) for x in inp[0][3:10]] if inp and len(inp[0]) >= 10 else []

        # Online selected q & sensor (from matched filter or last accepted filter)
        online_sel_sensor = None
        online_sel_q = None
        if matched_selected_uniq:
            fb_seq = matched_selected_uniq[0]["filter_binding"]["sequence"]
            for f in fs:
                if f.get("sequence") == fb_seq:
                    online_sel_sensor = int(f["sensor_id"])
                    online_sel_q = [float(x) for x in f["q"]]
                    break
        elif f_accepted:
            # If call completed at line 470, its chosen q is in the line 470 query inputs[0][3:10]
            if c["ended_at_470"] and end_q.get("inputs_p_then_q"):
                q470 = [float(x) for x in end_q["inputs_p_then_q"][0][3:10]]
                online_sel_q = q470
                # match to closest accepted filter
                best_f = min(
                    f_accepted,
                    key=lambda f: max(abs(a - b) for a, b in zip(f["q"], q470)),
                )
                online_sel_sensor = int(best_f["sensor_id"])
            else:
                online_sel_sensor = int(f_accepted[0]["sensor_id"])
                online_sel_q = [float(x) for x in f_accepted[0]["q"]]

        # Rejoin 2nd-branch indicator: >=2 accepted filters or time gap after first accepted filter
        post_first_acc_wall_s = 0.0
        if f_accepted:
            post_first_acc_wall_s = max(0.0, (end_mono - f_accepted[0]["monotonic_ns"]) / 1e9)

        calls_out.append({
            "call_idx": idx,
            "kind": c["kind"],
            "ended_at_470": c["ended_at_470"],
            "start_ros_s": start_ros / 1e9,
            "end_ros_s": end_ros / 1e9,
            "start_mono_ns": start_mono,
            "end_mono_ns": end_mono,
            "sim_dur_s": sim_s,
            "wall_dur_s": wall_s,
            "call_rtf": rtf,
            "model_wall_s": model_wall_s,
            "union_model_s": union_model_s,
            "branch_model_s": branch_model_s,
            "non_model_wall_s": max(0.0, wall_s - model_wall_s),
            "post_first_acc_wall_s": post_first_acc_wall_s,
            "n_queries": len(qs),
            "n_union_queries": len(union_qs),
            "n_branch_queries": len(rank_qs) + len(branch_qs),
            "n_points": len(points_xyz),
            "n_filters": len(fs),
            "n_filters_accepted": len(f_accepted),
            "n_filters_rejected": len(f_rejected),
            "filter_reject_reasons": rej_reasons,
            "filter_sensors": [int(f["sensor_id"]) for f in fs],
            "filter_seqs": f_seqs,
            "matched_selected_ros_s": [s["ros_ns"] / 1e9 for s in matched_selected_uniq],
            "matched_selected_tokens": [s.get("observation_token", "") for s in matched_selected_uniq],
            "online_sel_sensor": online_sel_sensor,
            "online_sel_q": online_sel_q,
            "points_xyz": points_xyz,
            "q_seed": q_seed,
            "filters_compact": [
                {
                    "seq": int(f.get("sequence", -1)),
                    "ros_s": f["ros_ns"] / 1e9,
                    "mono_ns": f["monotonic_ns"],
                    "sensor_id": int(f["sensor_id"]),
                    "reason": str(f.get("reason", "")),
                    "fov_pass": f.get("fov_pass"),
                    "los_pass": f.get("los_pass"),
                    "q": [float(x) for x in f.get("q", [])],
                }
                for f in fs
            ],
        })

    meta = {
        "n_compat_queries": len(compat_q),
        "compat_model_wall_s": sum(q.get("model_ns", 0) for q in compat_q) / 1e9,
        "n_selected_total": len(selected),
        "n_emitted_total": len(emitted_only),
    }
    return calls_out, meta


def _classify_call_outcomes(
    calls: List[Dict[str, Any]],
    commit_rows: List[Tuple[float, Dict[str, str], str]],
    regime_intervals: List[Dict[str, Any]],
    lp_rows: List[Tuple[float, Dict[str, str], str]],
    window_end_ros_s: float,
    reached: bool,
) -> None:
    """Assign mutually exclusive outcome to each call:
    - adopted_executed: selected/emitted AND at least one REPAIR commit occurred while active
    - rejected_fov_los: all per-sensor branches failed FOV/LOS filter (no accepted branch) and no commit executed
    - rejected_guard: selected/emitted, 0 commits while active, and final_gcdf rejected candidate(s)
    - rejected_vbc: selected/emitted, 0 commits while active, and exact_vbc rejected candidate(s)
    - rejected_qp_reach: selected/emitted, 0 commits while active, and QP/local planner rejected/infeasible
    - superseded: never selected (queued/overwritten/already seen before selection) OR selected but replaced/cleared before commit without gate rejection
    - timeout: call ended near window end (or selected right before 60s timeout) with no commit due to timeout
    """
    # Pre-index commits and rejections by ros timestamp
    commits = []
    rejects = []
    for ts, kv, body in commit_rows:
        src = kv.get("source", "")
        if "committed" in src:
            commits.append((ts, src, kv))
        elif "rejected" in src or "unsafe" in src:
            gate = "guard"
            if "vbc" in src.lower() or "vbc" in body.lower():
                gate = "vbc"
            elif "gcdf" in src.lower():
                gate = "guard"
            rejects.append((ts, gate, src))

    qp_fails = []
    for ts, kv, body in lp_rows:
        ev = kv.get("event", "")
        if any(k in ev for k in ("infeasible", "failed", "abort", "no_progress", "rejected")):
            qp_fails.append((ts, ev))

    # Build sorted list of all selection timestamps across calls to bound active lifetime
    all_sel_ts = sorted(t for c in calls for t in c["matched_selected_ros_s"])

    for idx, c in enumerate(calls):
        sel_ts_list = c["matched_selected_ros_s"]
        end_t = c["end_ros_s"]

        if c["n_filters"] > 0 and c["n_filters_accepted"] == 0 and not sel_ts_list:
            # All per-sensor branches rejected by FOV/LOS filter and fallback never selected
            c["outcome"] = "rejected"
            c["outcome_detail"] = "rejected_fov_los:" + (
                Counter(c["filter_reject_reasons"]).most_common(1)[0][0]
                if c["filter_reject_reasons"] else "filter"
            )
            continue

        if not sel_ts_list:
            # Never selected as active target (either superseded by newer/higher-priority obligation,
            # cleared before activation, or window ended while queued/computing)
            if (window_end_ros_s - end_t) < 1.5 and not reached:
                c["outcome"] = "timeout"
                c["outcome_detail"] = "timeout_before_selection"
            else:
                c["outcome"] = "superseded"
                c["outcome_detail"] = "superseded_unselected_queued_or_seen"
            continue

        # Was selected at least once; check active window [t_sel_first, t_next_sel_or_end]
        adopted_commit = False
        saw_vbc_rej = False
        saw_guard_rej = False
        saw_qp_fail = False
        near_timeout = False

        for t_sel in sel_ts_list:
            # Find next selection time > t_sel + 0.05
            t_next = window_end_ros_s
            for ts_other in all_sel_ts:
                if ts_other > t_sel + 0.05:
                    t_next = ts_other
                    break
            # Also bound by next transition out of REPAIR (to NORMAL/PROBE_NORMAL) after t_sel + 0.1
            for iv in regime_intervals:
                if iv["state"] == "REPAIR" and iv["t0"] <= t_sel + 0.5 and iv["t1"] >= t_sel:
                    t_next = min(t_next, iv["t1"] + 0.15)
                    break

            for ts, src, kv in commits:
                if t_sel - 0.05 <= ts <= t_next:
                    adopted_commit = True
                    break
            if adopted_commit:
                break
            for ts, gate, src in rejects:
                if t_sel - 0.05 <= ts <= t_next:
                    if gate == "vbc":
                        saw_vbc_rej = True
                    else:
                        saw_guard_rej = True
            for ts, ev in qp_fails:
                if t_sel - 0.05 <= ts <= t_next:
                    saw_qp_fail = True
            if (window_end_ros_s - t_sel) < 1.5 and not reached:
                near_timeout = True

        if adopted_commit:
            c["outcome"] = "adopted_executed"
            c["outcome_detail"] = "adopted_executed"
        elif saw_guard_rej:
            c["outcome"] = "rejected"
            c["outcome_detail"] = "rejected_guard"
        elif saw_vbc_rej:
            c["outcome"] = "rejected"
            c["outcome_detail"] = "rejected_vbc"
        elif saw_qp_fail:
            c["outcome"] = "rejected"
            c["outcome_detail"] = "rejected_reachability_qp"
        elif near_timeout:
            c["outcome"] = "timeout"
            c["outcome_detail"] = "timeout_after_selection"
        else:
            c["outcome"] = "superseded"
            c["outcome_detail"] = "superseded_or_seen_before_commit"


def analyze_window(item: Dict[str, Any]) -> Dict[str, Any]:
    tag = item["tag"]
    arm = item["arm"]
    src = item.get("_override_src") or _get_window_source(tag)
    if src is None:
        return {"tag": tag, "arm": arm, "error": "source_not_found"}

    audit = _list_audit_files(src)
    queries = _parse_jsonl(audit.get("queries"))
    filters = _parse_jsonl(audit.get("filters"))
    selected = _parse_jsonl(audit.get("selected"))
    emissions = _parse_jsonl(audit.get("target_emissions"))

    regime_txt = _read_text_from_source(src, ["native/regime_summary.csv", "regime_summary.csv"])
    commit_txt = _read_text_from_source(src, ["native/commit_summary.csv", "commit_summary.csv"])
    lp_txt = _read_text_from_source(src, ["native/local_planner_summary.csv", "local_planner_summary.csv"])

    regime_rows = _parse_kv_csv(regime_txt)
    commit_rows = _parse_kv_csv(commit_txt)
    lp_rows = _parse_kv_csv(lp_txt)
    regime_intervals = _extract_regime_intervals(regime_rows)
    repair_ivs = [iv for iv in regime_intervals if iv["state"] == "REPAIR"]

    window_end_ros_s = regime_rows[-1][0] if regime_rows else 60.0
    # Determine reached from window/result.json if not provided
    reached = bool(item.get("reached", False))
    res_txt = _read_text_from_source(src, ["window/result.json", "result.json"])
    if res_txt:
        try:
            rj = json.loads(res_txt)
            reached = bool(rj.get("reached", rj.get("success", reached)))
        except Exception:
            pass

    calls, meta = _segment_calls(queries, filters, selected, emissions)
    _classify_call_outcomes(calls, commit_rows, regime_intervals, lp_rows, window_end_ros_s, reached)

    # Assign calls to REPAIR episodes (a call belongs to a REPAIR episode if it overlaps [iv.t0 - 0.5, iv.t1]
    # or is the triggering call in PROBE_NORMAL/NORMAL immediately preceding that REPAIR episode).
    ep_counts = []
    for iv in repair_ivs:
        cnt = 0
        for c in calls:
            if c["end_ros_s"] >= iv["t0"] - 0.25 and c["start_ros_s"] <= iv["t1"] + 0.05:
                cnt += 1
        ep_counts.append(cnt)

    # Also tag each call with dominant regime state at start
    for c in calls:
        st_at = "UNKNOWN"
        for iv in regime_intervals:
            if iv["t0"] <= c["start_ros_s"] <= iv["t1"]:
                st_at = iv["state"]
                break
        c["start_regime"] = st_at
        c["tag"] = tag
        c["arm"] = arm
        c["scene"] = item.get("scene")
        c["repeat"] = item.get("repeat")

    q_task = _extract_q_task(src)

    # Guidance query stats for completeness
    guid_qs = [q for q in queries if q.get("role") == "guidance"]
    guid_model_s = sum(q.get("model_ns", 0) for q in guid_qs) / 1e9

    return {
        "tag": tag,
        "arm": arm,
        "scene": item.get("scene"),
        "repeat": item.get("repeat"),
        "reached": reached,
        "q_task": q_task,
        "n_calls": len(calls),
        "n_repair_episodes": len(repair_ivs),
        "calls_per_repair_ep": ep_counts,
        "calls": calls,
        "meta": meta,
        "n_guidance_queries": len(guid_qs),
        "guidance_model_wall_s": guid_model_s,
    }


def validate_w34_against_log(w34_res: Dict[str, Any]) -> Dict[str, Any]:
    """Compare segmented wall_dur_s against waypoint_generator.log qvis_ms."""
    nz = R39_RAW_DIR / "c642r39t1f3ap34021e1" / "native_original.zip"
    if not nz.is_file():
        return {"validated": False}
    log_qvis = []
    with zipfile.ZipFile(nz) as zf:
        txt = zf.read("logs/waypoint_generator.log").decode("utf-8", "replace")
        for ln in txt.splitlines():
            m = re.search(r"ADD obligation=(\d+) points=(\d+).*qvis_ms=([0-9.]+)", ln)
            if m:
                log_qvis.append({
                    "ob": int(m.group(1)),
                    "points": int(m.group(2)),
                    "log_qvis_s": float(m.group(3)) / 1000.0,
                })
    pairs = []
    for i, lq in enumerate(log_qvis):
        if i < len(w34_res["calls"]):
            c = w34_res["calls"][i]
            pairs.append({
                "ob": lq["ob"],
                "points_log": lq["points"],
                "points_seg": c["n_points"],
                "log_qvis_s": round(lq["log_qvis_s"], 4),
                "seg_wall_s": round(c["wall_dur_s"], 4),
                "diff_ms": round((c["wall_dur_s"] - lq["log_qvis_s"]) * 1000.0, 1),
                "rel_err_pct": round(100.0 * abs(c["wall_dur_s"] - lq["log_qvis_s"]) / max(lq["log_qvis_s"], 1e-6), 2),
            })
    return {"validated": True, "n_log": len(log_qvis), "n_seg": len(w34_res["calls"]), "pairs": pairs}


def analyze_x4() -> Dict[str, Any]:
    """Detailed X4 handshake anomaly analysis:
    1) F0L sc27 PROBE_NORMAL d=10.69 s
    2) ALL F3a' segments with d >= 1.0 s across all 58 windows.
    """
    # 1) F0L sc27
    f0l_tag = "c642r39t1f0l27023e1"
    f0l_src = _get_window_source(f0l_tag)
    f0l_reg = _parse_kv_csv(_read_text_from_source(f0l_src, ["native/regime_summary.csv"]))
    f0l_wp = _parse_kv_csv(_read_text_from_source(f0l_src, ["native/waypoint_summary.csv"]))
    f0l_com = _parse_kv_csv(_read_text_from_source(f0l_src, ["native/commit_summary.csv"]))
    f0l_va = _parse_kv_csv(_read_text_from_source(f0l_src, ["native/visibility_acquisition_summary.csv"]))
    f0l_audit = _list_audit_files(f0l_src)
    f0l_q = _parse_jsonl(f0l_audit.get("queries"))
    f0l_sel = _parse_jsonl(f0l_audit.get("selected"))

    # Find exact window start (t=0 of still_seg is relative to window motion start; let's check WAIT-1)
    w1 = json.load(open(WAIT1_JSON))
    f0l_w1 = [r for r in w1 if r["tag"] == f0l_tag][0]
    f0l_d_segs = [s for s in f0l_w1["still_segs"] if s["cats"]["d"] >= 1.0]

    # Extract chronological transitions in [sim_t0 - 0.5, sim_t1 + 0.5]
    s0 = f0l_d_segs[0]
    t0, t1 = s0["sim_t0_s"], s0["sim_t1_s"]
    f0l_events = []
    prev_r = None
    for ts, kv, body in f0l_reg:
        if t0 - 0.5 <= ts <= t1 + 0.5:
            sig = (kv.get("state"), kv.get("reason"))
            if sig != prev_r:
                f0l_events.append({"t_ros": round(ts, 3), "src": "regime", "state": sig[0], "reason": sig[1]})
                prev_r = sig
    prev_w = None
    for ts, kv, body in f0l_wp:
        if t0 - 0.5 <= ts <= t1 + 0.5:
            sig = (kv.get("active"), kv.get("ready"), kv.get("seen"))
            if sig != prev_w:
                f0l_events.append({"t_ros": round(ts, 3), "src": "waypoint", "active": sig[0], "ready": sig[1], "seen": sig[2]})
                prev_w = sig
    for ts, kv, body in f0l_com:
        if t0 - 0.5 <= ts <= t1 + 0.5:
            src_c = kv.get("source", "")
            if any(k in src_c for k in ("rejected", "unsafe", "committed")):
                f0l_events.append({"t_ros": round(ts, 3), "src": "commit", "event": src_c})
    for s in f0l_sel:
        ts = s["ros_ns"] / 1e9
        if t0 - 0.5 <= ts <= t1 + 0.5:
            f0l_events.append({"t_ros": round(ts, 3), "src": "viscdf_selected", "token": s.get("observation_token")})
    q_in = [q for q in f0l_q if q.get("role") == "selection" and t0 - 0.5 <= q["ros_ns"] / 1e9 <= t1 + 0.5]
    f0l_events.sort(key=lambda e: e["t_ros"])

    # 2) ALL F3a' segments with d >= 1.0 s
    f3_d_segs = []
    for r in w1:
        if r["arm"] == "F3ap":
            for seg in r["still_segs"]:
                if seg["cats"]["d"] >= 1.0:
                    tag = r["tag"]
                    src = _get_window_source(tag)
                    reg = _parse_kv_csv(_read_text_from_source(src, ["native/regime_summary.csv"]))
                    com = _parse_kv_csv(_read_text_from_source(src, ["native/commit_summary.csv"]))
                    lp = _parse_kv_csv(_read_text_from_source(src, ["native/local_planner_summary.csv"]))
                    wp = _parse_kv_csv(_read_text_from_source(src, ["native/waypoint_summary.csv"]))
                    tr = _parse_kv_csv(_read_text_from_source(src, ["native/tracker_summary.csv"]))
                    st0, st1 = seg["sim_t0_s"], seg["sim_t1_s"]

                    reg_changes = []
                    pr = None
                    for ts, kv, _ in reg:
                        if st0 - 0.5 <= ts <= st1 + 0.5:
                            sig = (kv.get("state"), kv.get("reason"))
                            if sig != pr:
                                reg_changes.append({"t": round(ts, 3), "state": sig[0], "reason": sig[1]})
                                pr = sig
                    com_evs = [
                        {"t": round(ts, 3), "src": kv.get("source", "")}
                        for ts, kv, _ in com
                        if st0 - 0.2 <= ts <= st1 + 0.2 and kv.get("source", "") != "selector_cycle_complete_no_pending_candidate"
                    ]
                    lp_evs = Counter(
                        kv.get("event", "")
                        for ts, kv, _ in lp
                        if st0 <= ts <= st1
                    )
                    tr_states = Counter(
                        kv.get("execution_state", "")
                        for ts, kv, _ in tr
                        if st0 <= ts <= st1
                    )
                    wp_changes = []
                    pw = None
                    for ts, kv, _ in wp:
                        if st0 - 0.5 <= ts <= st1 + 0.5:
                            sig = (kv.get("active"), kv.get("ready"))
                            if sig != pw:
                                wp_changes.append({"t": round(ts, 3), "active": sig[0], "ready": sig[1]})
                                pw = sig
                    f3_d_segs.append({
                        "tag": tag,
                        "scene": r["scene"],
                        "repeat": r["repeat"],
                        "reached": r["reached"],
                        "contacts": r["contacts"],
                        "seg": seg,
                        "regime_changes": reg_changes,
                        "commit_events": com_evs[:10],
                        "lp_event_counts": dict(lp_evs),
                        "tracker_states": dict(tr_states),
                        "waypoint_changes": wp_changes,
                    })

    return {
        "f0l_sc27": {
            "tag": f0l_tag,
            "seg": s0,
            "n_selection_queries_in_seg": len(q_in),
            "first_sel_q_ros": round(q_in[0]["ros_ns"] / 1e9, 3) if q_in else None,
            "last_sel_q_ros": round(q_in[-1]["ros_ns"] / 1e9, 3) if q_in else None,
            "events": f0l_events,
        },
        "f3ap_d_ge_1s": f3_d_segs,
    }


def main() -> None:
    t_start = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "DR").mkdir(parents=True, exist_ok=True)

    # Load all Round 39 completed windows for F3ap, F0L, Cand-AV-G from preregistration_TEST_R{1,2}.json
    target_rows = []
    for rep in (1, 2):
        reg = json.loads((R39_RAW_DIR / f"preregistration_TEST_R{rep}.json").read_text())
        for r in reg["rows"]:
            if r["user_stack"] in TARGET_ARMS:
                tag = f"c642{r['group']}{r['case']}e{r['repeat']}"
                target_rows.append({
                    "tag": tag,
                    "arm": r["user_stack"],
                    "scene": int(r["generated_scene_index"]),
                    "repeat": rep,
                    "stratum": r.get("difficulty_stratum", ""),
                })
    assert len(target_rows) == 174, f"Expected 174 target windows, got {len(target_rows)}"
    print(f"Loaded {len(target_rows)} target windows across {sorted(TARGET_ARMS.keys())}")

    # Run parallel per-window analysis
    results: List[Dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        for res in ex.map(analyze_window, target_rows):
            results.append(res)

    # Also analyze VIS-1 sc27 demo window
    demo_item = {
        "tag": "c642vis1f3ap27023e1",
        "arm": "F3ap_demo",
        "scene": 27,
        "repeat": 0,
        "reached": True,
        "_override_src": ("dir", DEMO_SC27_DIR),
    }
    demo_res = analyze_window(demo_item)

    # Validate segmentation against w34 ground-truth log
    w34_res = next(r for r in results if r["tag"] == "c642r39t1f3ap34021e1")
    w34_val = validate_w34_against_log(w34_res)
    print("w34 log validation:", json.dumps(w34_val, ensure_ascii=False))

    # Aggregate X1 by arm
    x1_summary: Dict[str, Any] = {}
    for arm_code in ("F3ap", "F0L", "Cand-AV-G"):
        arm_wins = [r for r in results if r["arm"] == arm_code]
        all_calls = [c for r in arm_wins for c in r["calls"]]
        sim_durs = [c["sim_dur_s"] for c in all_calls]
        wall_durs = [c["wall_dur_s"] for c in all_calls]
        rtfs = [c["call_rtf"] for c in all_calls if math.isfinite(c["call_rtf"])]
        model_durs = [c["model_wall_s"] for c in all_calls]
        non_model_durs = [c["non_model_wall_s"] for c in all_calls]
        post_acc_durs = [c["post_first_acc_wall_s"] for c in all_calls]
        ep_counts = [cnt for r in arm_wins for cnt in r["calls_per_repair_ep"]]

        out_cnt = Counter(c["outcome"] for c in all_calls)
        detail_cnt = Counter(c["outcome_detail"] for c in all_calls)
        total_wall = sum(wall_durs)
        total_sim = sum(sim_durs)
        unexec_wall = sum(c["wall_dur_s"] for c in all_calls if c["outcome"] != "adopted_executed")
        unexec_sim = sum(c["sim_dur_s"] for c in all_calls if c["outcome"] != "adopted_executed")

        x1_summary[arm_code] = {
            "n_windows": len(arm_wins),
            "n_calls": len(all_calls),
            "calls_per_window_p50": round(pct([r["n_calls"] for r in arm_wins], 50), 2),
            "n_repair_episodes": len(ep_counts),
            "calls_per_repair_ep_p50": round(pct(ep_counts, 50), 2),
            "calls_per_repair_ep_p95": round(pct(ep_counts, 95), 2),
            "calls_per_repair_ep_max": max(ep_counts) if ep_counts else 0,
            "sim_dur_s": {
                "p50": round(pct(sim_durs, 50), 4),
                "p95": round(pct(sim_durs, 95), 4),
                "max": round(max(sim_durs), 4) if sim_durs else 0.0,
                "mean": round(statistics.mean(sim_durs), 4) if sim_durs else 0.0,
            },
            "wall_dur_s": {
                "p50": round(pct(wall_durs, 50), 4),
                "p95": round(pct(wall_durs, 95), 4),
                "max": round(max(wall_durs), 4) if wall_durs else 0.0,
                "mean": round(statistics.mean(wall_durs), 4) if wall_durs else 0.0,
            },
            "call_rtf": {
                "p50": round(pct(rtfs, 50), 3),
                "p05": round(pct(rtfs, 5), 3),
                "p95": round(pct(rtfs, 95), 3),
            },
            "model_wall_frac": round(sum(model_durs) / max(total_wall, 1e-9), 4),
            "non_model_wall_frac": round(sum(non_model_durs) / max(total_wall, 1e-9), 4),
            "post_first_acc_wall_frac": round(sum(post_acc_durs) / max(total_wall, 1e-9), 4),
            "outcome_counts": dict(out_cnt),
            "outcome_pct": {k: round(100.0 * v / max(len(all_calls), 1), 2) for k, v in out_cnt.items()},
            "outcome_detail_counts": dict(detail_cnt),
            "unexecuted_call_pct": round(100.0 * sum(1 for c in all_calls if c["outcome"] != "adopted_executed") / max(len(all_calls), 1), 2),
            "unexecuted_wall_time_pct": round(100.0 * unexec_wall / max(total_wall, 1e-9), 2),
            "unexecuted_sim_time_pct": round(100.0 * unexec_sim / max(total_sim, 1e-9), 2),
            "total_wall_s": round(total_wall, 2),
            "total_sim_s": round(total_sim, 2),
        }

    # sc27 scored vs demo comparison
    sc27_scored = next(r for r in results if r["tag"] == "c642r39t1f3ap27023e1")
    sc27_cmp = {
        "scored": {
            "tag": sc27_scored["tag"],
            "n_calls": sc27_scored["n_calls"],
            "total_sim_s": round(sum(c["sim_dur_s"] for c in sc27_scored["calls"]), 3),
            "total_wall_s": round(sum(c["wall_dur_s"] for c in sc27_scored["calls"]), 3),
            "calls": [
                {
                    "idx": c["call_idx"],
                    "start_ros_s": round(c["start_ros_s"], 3),
                    "end_ros_s": round(c["end_ros_s"], 3),
                    "sim_s": round(c["sim_dur_s"], 3),
                    "wall_s": round(c["wall_dur_s"], 3),
                    "rtf": round(c["call_rtf"], 3) if math.isfinite(c["call_rtf"]) else None,
                    "model_wall_s": round(c["model_wall_s"], 3),
                    "post_acc_wall_s": round(c["post_first_acc_wall_s"], 3),
                    "n_q": c["n_queries"],
                    "n_pts": c["n_points"],
                    "n_f": c["n_filters"],
                    "outcome": c["outcome"],
                    "detail": c["outcome_detail"],
                }
                for c in sc27_scored["calls"]
            ],
        },
        "demo": {
            "tag": demo_res["tag"],
            "n_calls": demo_res["n_calls"],
            "total_sim_s": round(sum(c["sim_dur_s"] for c in demo_res["calls"]), 3),
            "total_wall_s": round(sum(c["wall_dur_s"] for c in demo_res["calls"]), 3),
            "calls": [
                {
                    "idx": c["call_idx"],
                    "start_ros_s": round(c["start_ros_s"], 3),
                    "end_ros_s": round(c["end_ros_s"], 3),
                    "sim_s": round(c["sim_dur_s"], 3),
                    "wall_s": round(c["wall_dur_s"], 3),
                    "rtf": round(c["call_rtf"], 3) if math.isfinite(c["call_rtf"]) else None,
                    "model_wall_s": round(c["model_wall_s"], 3),
                    "post_acc_wall_s": round(c["post_first_acc_wall_s"], 3),
                    "n_q": c["n_queries"],
                    "n_pts": c["n_points"],
                    "n_f": c["n_filters"],
                    "outcome": c["outcome"],
                    "detail": c["outcome_detail"],
                }
                for c in demo_res["calls"]
            ],
        },
    }

    # Select 20 F3a' primary calls for X2 offline replay:
    # 8 near p50, 8 near p95, 4 slowest (by wall_dur_s, deduplicated)
    f3_wins_by_tag = {r["tag"]: r for r in results if r["arm"] == "F3ap"}
    f3_primary_calls = [
        c for r in results if r["arm"] == "F3ap"
        for c in r["calls"]
        if c["kind"] == "primary" and len(c["points_xyz"]) > 0 and len(c["q_seed"]) == 7
    ]
    f3_primary_calls.sort(key=lambda c: c["wall_dur_s"])
    n_p = len(f3_primary_calls)
    idx_p50_start = max(0, n_p // 2 - 4)
    idx_p50 = list(range(idx_p50_start, idx_p50_start + 8))
    idx_p95_center = min(n_p - 5, int(round(0.95 * (n_p - 1))))
    idx_p95_start = max(idx_p50[-1] + 1, min(n_p - 12, idx_p95_center - 4))
    idx_p95 = list(range(idx_p95_start, idx_p95_start + 8))
    idx_max = list(range(n_p - 4, n_p))

    selected_20 = []
    for bucket, indices in [("p50", idx_p50), ("p95", idx_p95), ("max", idx_max)]:
        for rank_i in indices:
            c = dict(f3_primary_calls[rank_i])
            c["x2_bucket"] = bucket
            c["x2_rank"] = rank_i
            c["x2_total"] = n_p
            c["q_task"] = f3_wins_by_tag[c["tag"]].get("q_task")
            selected_20.append(c)

    # X4 analysis
    x4_res = analyze_x4()

    # X0 definitions (verified directly from Round 40 P6 & WAIT-1 code)
    x0_res = {
        "label": "post_unblinding_exploratory / 揭盲后探索性",
        "r39_r40_cycle_definition": {
            "reported_p50_ms": 67.6,
            "reported_p95_ms": 405.0,
            "source_script": "experiments/viscdf_round40/p6_fact_sheet40.py (full_cycle_plan_plus_guard)",
            "start_event": "local_planner_summary.csv event=plan_started (C++ local_sparse_scp_planner_node)",
            "end_event": "local_planner_summary.csv candidate_published + commit_summary.csv candidate_total_safety_pipeline_ms (final_gcdf_roundtrip_ms + exact_vbc_roundtrip_ms)",
            "includes_viscdf_viewpoint_generation": False,
            "note": "P6 viscdf_sel_ms only timed target_emissions_*.jsonl end_monotonic_ns - begin_monotonic_ns (ROS publish/serialization ~0.2-2ms), NOT PerSensorVisibilityRuntime.generate().",
        },
        "wait1_a_viscdf_boundary": {
            "source_script": "experiments/viscdf_wait1/wait1_attribution.py",
            "boundary_events": "REPAIR mode with waypoint_summary (active==0 or ready==0), covered by viscdf_audit/queries_*.jsonl bursts (gap<=2.5s, +0.1s pad) or within 2.0s of local_planner_summary event=waiting_visibility_obligation (plus any still ticks inside active queries_*.jsonl bursts).",
        },
    }

    # Save outputs
    (OUT_DIR / "X0_definitions.json").write_text(json.dumps(x0_res, indent=2, ensure_ascii=False))
    (OUT_DIR / "X1_summary.json").write_text(json.dumps({
        "label": "post_unblinding_exploratory / 揭盲后探索性",
        "w34_validation": w34_val,
        "by_arm": x1_summary,
        "sc27_scored_vs_demo": sc27_cmp,
    }, indent=2, ensure_ascii=False))
    (OUT_DIR / "x2_selected_20_calls.json").write_text(json.dumps(selected_20, indent=2, ensure_ascii=False))
    (OUT_DIR / "X4_handshake_anomalies.json").write_text(json.dumps({
        "label": "post_unblinding_exploratory / 揭盲后探索性",
        **x4_res,
    }, indent=2, ensure_ascii=False))

    # Print concise stdout digest
    print("\n=== X1 SUMMARY BY ARM ===")
    for arm_code in ("F3ap", "F0L", "Cand-AV-G"):
        s = x1_summary[arm_code]
        print(f"[{arm_code}] calls={s['n_calls']} ep={s['n_repair_episodes']} calls/ep p50={s['calls_per_repair_ep_p50']} p95={s['calls_per_repair_ep_p95']} max={s['calls_per_repair_ep_max']}")
        print(f"  sim_s  p50/p95/max = {s['sim_dur_s']['p50']:.3f} / {s['sim_dur_s']['p95']:.3f} / {s['sim_dur_s']['max']:.3f}")
        print(f"  wall_s p50/p95/max = {s['wall_dur_s']['p50']:.3f} / {s['wall_dur_s']['p95']:.3f} / {s['wall_dur_s']['max']:.3f} | rtf p50={s['call_rtf']['p50']}")
        print(f"  model_frac={s['model_wall_frac']*100:.1f}% non_model={s['non_model_wall_frac']*100:.1f}% post_first_acc={s['post_first_acc_wall_frac']*100:.1f}%")
        print(f"  outcomes={s['outcome_counts']} ({s['outcome_pct']})")
        print(f"  detail={s['outcome_detail_counts']}")
        print(f"  unexec: calls={s['unexecuted_call_pct']}% wall_time={s['unexecuted_wall_time_pct']}% sim_time={s['unexecuted_sim_time_pct']}%")

    print("\n=== SC27 SCORED vs DEMO ===")
    print("SCORED:", json.dumps(sc27_cmp["scored"], ensure_ascii=False))
    print("DEMO  :", json.dumps(sc27_cmp["demo"], ensure_ascii=False))

    print("\n=== X4 F0L SC27 ===")
    print(json.dumps(x4_res["f0l_sc27"], ensure_ascii=False)[:1500])
    print("\n=== X4 F3a' d>=1.0s ===")
    for row in x4_res["f3ap_d_ge_1s"]:
        print(f"  {row['tag']} sc={row['scene']} r={row['repeat']} reached={row['reached']} contacts={row['contacts']} seg=({row['seg']['sim_t0_s']}..{row['seg']['sim_t1_s']}, dur={row['seg']['dur_s']}, d={row['seg']['cats']['d']}, mode={row['seg']['dom_mode']}, end={row['seg']['end_event']})")
        print(f"    reg={row['regime_changes']}")
        print(f"    com={row['commit_events'][:6]}")
        print(f"    lp={row['lp_event_counts']} tr={row['tracker_states']} wp={row['waypoint_changes']}")

    print(f"\nElapsed: {time.monotonic() - t_start:.2f}s | Selected 20 F3a' primary calls from {n_p} total")


if __name__ == "__main__":
    main()

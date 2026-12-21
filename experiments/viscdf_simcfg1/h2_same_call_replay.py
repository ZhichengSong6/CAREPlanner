#!/usr/bin/env python3
"""SPD-2 H2: Exact Same-Call Offline Replay of ALL H1 Online VisCDF Calls (1T, P-core 0)
+ 53 vs 39 Query Count Audit + 4-Way Gap Decomposition (E-core / In-process wait / Workload / Other).
"""
from __future__ import annotations

import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["TORCH_NUM_THREADS"] = "1"
os.environ["TORCH_INTEROP_NUM_THREADS"] = "1"

import numpy as np
import torch

ROOT = Path("/home/zhicheng/Project/CAREPlanner")
WT = ROOT / ".worktrees/viscdf-paper-round26"
STUDY = ROOT / "outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff"
OUT_H1 = STUDY / "viscdf_simcfg1/H1"
OUT_H2 = STUDY / "viscdf_simcfg1/H2"
FROZEN_TREE = ROOT / ".runtime_tmp/viscdf_round38/F3a_prime/tree"
FROZEN_SCRIPTS = FROZEN_TREE / "src/care_visibility_cdf/scripts"
F3AP_F_SRC = WT / "experiments/viscdf_fast1/f3ap_f_src"
P4_DEV_VAL = STUDY / "viscdf_round38/P4/p4_dev_validation.json"


def pct(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    a = np.asarray(vals, dtype=np.float64)
    return float(np.percentile(a, p))


def load_h1_online_calls() -> List[Dict[str, Any]]:
    """Pair every H1 hybrid_call in obs_research_trace.jsonl with its generation_started,
    generated, viscdf_audit online n_queries, and H1 schedstat slice."""
    p4 = {f"sc{int(r['layout']):02d}": r["q_goal_eval"] for r in json.loads(P4_DEV_VAL.read_text())["layouts"]}
    sys.path.insert(0, str(WT / "experiments/viscdf_wait2"))
    import wait2_x0_x1_x4 as w2

    calls: List[Dict[str, Any]] = []
    for slot_p in sorted(OUT_H1.glob("slot_*_L1P_*.json")):
        sd = json.loads(slot_p.read_text())
        art = Path(sd["artifacts_dir"])
        tp = art / "obs_research_trace.jsonl"
        events = [json.loads(ln) for ln in tp.read_text(errors="replace").splitlines() if ln.strip()]

        # Extract online calls via w2 from preserved viscdf_audit
        w2_res = w2.analyze_window({
            "tag": sd["tag"], "arm": "F3ap", "scene": int(sd["layout"]),
            "repeat": int(sd["repeat"]), "reached": bool(sd["reached"]),
            "_override_src": ("dir", art),
        })
        w2_calls = w2_res["calls"]
        sched_calls = sd.get("viscdf_schedstat_calls", [])

        # Pair generation_started -> hybrid_call -> generated
        gen_starts = [e for e in events if e.get("stage") == "generation_started"]
        hyb_calls = [e for e in events if e.get("stage") == "hybrid_call"]
        gen_ends = [e for e in events if e.get("stage") == "generated"]
        assert len(hyb_calls) == len(gen_starts) == len(gen_ends), (
            f"Trace mismatch in {slot_p.name}: {len(gen_starts)}/{len(hyb_calls)}/{len(gen_ends)}"
        )

        # Also extract q_task from sim1_diag.bag predicted/task trajectory if available
        q_task_by_stamp: Dict[int, List[float]] = {}
        last_task_q = p4.get(sd["scene"])
        try:
            import rosbag
            with rosbag.Bag(str(art / "sim1_diag.bag"), "r") as bag:
                for topic, msg, _ in bag.read_messages(topics=["/care_planner/optimized_trajectory", "/care_planner/task_trajectory"]):
                    if msg.points:
                        st_ns = int(msg.header.stamp.to_nsec())
                        q_end = list(msg.points[-1].positions[:7])
                        if topic.endswith("optimized_trajectory"):
                            q_task_by_stamp[st_ns] = q_end
                        else:
                            last_task_q = q_end
        except Exception:
            pass

        for idx, (gs, hc, ge) in enumerate(zip(gen_starts, hyb_calls, gen_ends)):
            hyb = hc["fields"]["hybrid"]
            tr = hyb.get("task_rejoin") or {}
            cands = tr.get("candidates") or []
            ctx_q_task = (tr.get("context") or {}).get("q_task")
            src_stamp = int(gs["fields"].get("source_trajectory_stamp_ns") or 0)
            q_task = ctx_q_task or q_task_by_stamp.get(src_stamp) or last_task_q or hc["fields"]["branch_seed_q"]
            ros_per_wall = float(cands[0].get("ros_per_wall_s", 1.0)) if cands else 1.0
            pref = (hyb.get("sensor_priority") or {}).get("requested_sensor_ids") or []
            corridor_wall_ms = sum(
                float((c.get("corridor_preview") or {}).get("wall_ms") or 0.0)
                for c in cands
            )
            pair_costs_rec = (tr.get("task_corridor_pair") or {}).get("costs") or []
            if pair_costs_rec:
                corridor_wall_ms += max(float((x or {}).get("wall_ms") or 0.0) for x in pair_costs_rec)
            # Match w2_call and sched_call by monotonic_s proximity
            t_mono_end_ns = int(round(float(hc["monotonic_s"]) * 1e9))
            best_w2 = min(w2_calls, key=lambda c: abs(int(c["end_mono_ns"]) - t_mono_end_ns)) if w2_calls else None
            w2_idx = w2_calls.index(best_w2) if best_w2 is not None else -1
            sc = sched_calls[w2_idx] if (0 <= w2_idx < len(sched_calls)) else {}

            calls.append({
                "slot": sd["slot"],
                "scene": sd["scene"],
                "repeat": sd["repeat"],
                "call_idx_in_slot": idx,
                "ros_s": float(gs["ros_s"]),
                "points_xyz": hc["fields"]["points"],
                "measured_seed_q": gs["fields"]["measured_seed_q"],
                "q_zero_online": hc["fields"]["q_zero"],
                "branch_seed_q": hc["fields"]["branch_seed_q"],
                "q_task": q_task,
                "ros_per_wall_s": ros_per_wall,
                "preferred_sensor_ids": [int(x) for x in pref],
                "preference_reason": (hyb.get("sensor_priority") or {}).get("reason", ""),
                "online_total_compute_ms": float(ge["fields"]["compute_ms"]),
                "online_hybrid_compute_ms": float(hyb.get("compute_ms") or 0.0),
                "online_stage1_ms": max(0.0, float(ge["fields"]["compute_ms"]) - float(hyb.get("compute_ms") or 0.0)),
                "online_w2_wall_ms": float(best_w2["wall_dur_s"]) * 1000.0 if best_w2 else float(ge["fields"]["compute_ms"]),
                "online_w2_n_queries": int(best_w2["n_queries"]) if best_w2 else 0,
                "online_w2_n_union_q": int(best_w2["n_union_queries"]) if best_w2 else 0,
                "online_w2_n_branch_q": int(best_w2["n_branch_queries"]) if best_w2 else 0,
                "online_accepted": bool(hyb.get("accepted")),
                "online_selected_sensor_id": int(hyb.get("selected_sensor_id", -1)),
                "online_selected_q_vis": hyb.get("selected_q_vis"),
                "online_n_attempts": len(hyb.get("attempts") or []),
                "online_n_candidates": len(cands),
                "online_selected_by": tr.get("selected_by", ""),
                "online_corridor_wall_ms": round(corridor_wall_ms, 2),
                "online_corridor_previews": [
                    {
                        "sensor_id": c.get("sensor_id"),
                        "preview": c.get("corridor_preview"),
                    }
                    for c in cands
                ],
                "online_pair_costs": pair_costs_rec,
                "schedstat": sc,
            })
    return calls


def main() -> None:
    OUT_H2.mkdir(parents=True, exist_ok=True)
    os.sched_setaffinity(0, {0})
    torch.set_num_threads(1)

    calls = load_h1_online_calls()
    print(f"Loaded {len(calls)} exact online H1 VisCDF calls from obs_research_trace.jsonl", flush=True)

    audit_dir = Path("/tmp/simcfg1_h2_replay_audit")
    if audit_dir.exists():
        shutil.rmtree(audit_dir, ignore_errors=True)
    audit_dir.mkdir(parents=True, exist_ok=True)

    os.environ["CARE_SIM_CLOCK_DEADLINES"] = "true"
    os.environ["CARE_COMPLETION_PRUNE_ENABLED"] = "true"
    os.environ["CARE_TASK_FIRST_RESEARCH"] = "true"
    os.environ["CARE_TASK_POSE_RANKING"] = "true"
    os.environ["CARE_TASK_CORRIDOR"] = "legacy"
    os.environ["CARE_REPAIR_UNKNOWN_SOFT"] = "true"
    os.environ["CARE_VISCDF_AUDIT_LOG"] = "true"
    os.environ["CARE_VISCDF_AUDIT_DIR"] = str(audit_dir)
    os.environ["CARE_AV_RANDOM_VIEW"] = "false"
    os.environ["CARE_AV_ANALYTIC_SCORE"] = "false"
    os.environ["CARE_VISCDF_ONLY_VIEW_SEARCH"] = "false"
    os.environ["CARE_VISIBILITY_BACKEND"] = "r1"
    os.environ["ROS_PACKAGE_PATH"] = f"{FROZEN_TREE / 'src'}:/opt/ros/noetic/share"

    sys.path.insert(0, str(FROZEN_SCRIPTS))
    sys.path.insert(0, str(F3AP_F_SRC))
    sys.path.insert(0, str(WT / "experiments/viscdf_fast1"))
    for sp in (str(ROOT / "devel/lib/python3/dist-packages"), "/opt/ros/noetic/lib/python3/dist-packages", "/usr/lib/python3/dist-packages"):
        if sp not in sys.path and os.path.isdir(sp):
            sys.path.append(sp)

    import fast1_f0_replay as f0
    import task_deadlines
    import viscdf_query_audit
    import observation_task_rejoin as otr
    from evaluate_direct_vs_projection_ascent import (
        learned_ascent_step,
        learned_projection_step,
        model_value_and_grad_q,
    )
    from r1_visibility_model import HierarchicalUnionView, load_r1_checkpoint
    from per_sensor_visibility_runtime import PerSensorVisibilityRuntime
    from observation_task_rejoin import task_rejoin_context
    from observation_corridor_cost import body_path_probes, paired_legacy_corridor_costs, snapshot_cost

    sim_clock = {"t": 18.0, "t0": time.perf_counter(), "rate": 1.0}

    def sim_now_s() -> float:
        return sim_clock["t"] + (time.perf_counter() - sim_clock["t0"]) * sim_clock["rate"]

    def sim_now_ns() -> int:
        return int(sim_now_s() * 1e9)

    task_deadlines.task_now = lambda ros_now=None: sim_now_s() if ros_now is None else ros_now()
    otr.task_now = task_deadlines.task_now
    viscdf_query_audit.QueryAudit.stamp = staticmethod(sim_now_ns)

    device = torch.device("cpu")
    r1_model, r1_ckpt = load_r1_checkpoint(str(f0.CHECKPOINT), device)
    union_model = HierarchicalUnionView(r1_model.full_model).eval()
    runtime = PerSensorVisibilityRuntime(
        checkpoint_path=str(f0.CHECKPOINT),
        reference_urdf_path=str(f0.REF_URDF),
        self_filter_urdf_path=str(f0.SELF_URDF),
        device=device,
        q_min=f0.DEFAULT_Q_MIN,
        q_max=f0.DEFAULT_Q_MAX,
        projection_iters=10,
        projection_damping=0.5,
        projection_epsilon_f=0.03,
        projection_max_step_norm=0.25,
        root_refine_iters=12,
        root_tolerance_f=0.002,
        branch_ascent_steps=1,
        branch_step_size=0.05,
        branch_max_step_norm=0.25,
        branch_fallback_ascent_steps=8,
        max_branch_attempts=4,
        min_conservative_g=0.0,
        require_primitive_los=True,
        allow_nominal_proposals=True,
        r1_bundle=(r1_model, r1_ckpt),
    )
    runtime.warmup()
    q_min_t = torch.tensor(f0.DEFAULT_Q_MIN, dtype=torch.float32, device=device)
    q_max_t = torch.tensor(f0.DEFAULT_Q_MAX, dtype=torch.float32, device=device)
    stage1_fn = f0.build_frozen_stage1_runner(
        union_model, q_min_t, q_max_t, device,
        model_value_and_grad_q, learned_projection_step, learned_ascent_step,
    )

    def count_audit_queries() -> int:
        tot = 0
        for fp in audit_dir.glob("queries_*.jsonl"):
            tot += sum(1 for ln in fp.read_text(errors="replace").splitlines() if ln.strip())
        return tot

    def make_corridor_stub(unk_frac: float):
        return f0.make_recorded_snapshot_stub(sim_now_ns, unknown_frac=unk_frac)

    def replay_one(c: Dict[str, Any], idx: int, exact_mode: bool) -> Dict[str, Any]:
        pts = np.asarray(c["points_xyz"], dtype=np.float64).reshape(-1, 3)
        q_seed = np.asarray(c["branch_seed_q"], dtype=np.float64).reshape(7)
        q_task = np.asarray(c["q_task"] if exact_mode else c["branch_seed_q"], dtype=np.float64).reshape(7)

        # Infer online unknown fraction from recorded corridor preview if exact_mode
        unk_frac = 0.25
        if exact_mode and c["online_corridor_previews"]:
            pv = (c["online_corridor_previews"][0] or {}).get("preview") or {}
            rej = pv.get("rejoin") or {}
            app = pv.get("approach") or {}
            tot_p = int(rej.get("probes") or 0) + int(app.get("probes") or 0)
            tot_u = int(rej.get("unknown") or 0) + int(app.get("unknown") or 0)
            if tot_p > 0:
                unk_frac = float(tot_u) / float(tot_p)
        corridor_query = make_corridor_stub(unk_frac)

        pv_by_idx = [x.get("preview") for x in (c.get("online_corridor_previews") or [])]
        pv_cursor = {"i": 0}
        pair_rec = c.get("online_pair_costs") or []

        def task_corridor_preview(q, context):
            tic = time.monotonic()
            approach = body_path_probes(runtime, context["q_start"], q)
            rejoin_leg = body_path_probes(runtime, q, context["q_task"])
            points = sorted(set(approach + rejoin_leg))
            resp = corridor_query(f0._FakeReq(points))
            res = snapshot_cost(resp, points, approach, rejoin_leg, sim_now_ns(), 0.6)
            if exact_mode and pv_cursor["i"] < len(pv_by_idx) and isinstance(pv_by_idx[pv_cursor["i"]], dict):
                rec_pv = dict(pv_by_idx[pv_cursor["i"]])
                rec_pv["wall_ms"] = 1000.0 * (time.monotonic() - tic)
                pv_cursor["i"] += 1
                return rec_pv
            pv_cursor["i"] += 1
            res["wall_ms"] = 1000.0 * (time.monotonic() - tic)
            return res

        def task_legacy_corridor_pair(candidates, context):
            started = time.monotonic()
            deadline = started + max(0.0, float(context.get("paired_remaining_s", 0.0)))
            def query(points):
                return None if time.monotonic() >= deadline else corridor_query(f0._FakeReq(points))
            costs = paired_legacy_corridor_costs(runtime, candidates, context, query, sim_now_ns, 0.6)
            if exact_mode and len(pair_rec) == len(candidates):
                costs = [dict(x) for x in pair_rec]
            elif time.monotonic() > deadline:
                costs = [dict(status="unavailable", reason="existing_comparison_budget") for _ in candidates]
            for cost in costs:
                cost["wall_ms"] = 1000.0 * (time.monotonic() - started)
            return costs

        q_before = count_audit_queries()
        sim_clock["t"] = float(c["ros_s"])
        sim_clock["rate"] = float(c["ros_per_wall_s"]) if exact_mode else 1.0
        t0 = time.perf_counter()
        sim_clock["t0"] = t0
        q_zero_np, union_q_vis_np, _ = stage1_fn(pts, q_seed)
        t1 = time.perf_counter()
        rejoin = task_rejoin_context(q_seed, q_task, f0.V_LIM, f0.A_LIM, dict(topic="replay", stamp_ns=sim_now_ns()))
        rejoin["ros_per_wall_s"] = sim_clock["rate"]
        rejoin["corridor_evaluator"] = task_corridor_preview
        rejoin["paired_corridor_evaluator"] = task_legacy_corridor_pair
        rejoin["corridor_pair_kind"] = "legacy_common_snapshot"
        opts: Dict[str, Any] = {"task_rejoin": rejoin}
        if exact_mode and c["preferred_sensor_ids"]:
            opts["preferred_sensor_ids"] = list(c["preferred_sensor_ids"])
            opts["preference_reason"] = c["preference_reason"] or "all_points_above_z_threshold"
        hybrid = runtime.generate(pts, q_zero_np, branch_seed_row=q_seed, **opts)
        final_q = hybrid["selected_q_vis"] if hybrid.get("accepted") else union_q_vis_np.tolist()
        if hybrid.get("accepted"):
            with torch.no_grad():
                _x = torch.tensor(pts, device=device, dtype=torch.float32)
                _qv = torch.tensor(np.asarray(final_q, dtype=np.float32).reshape(1, 7), device=device)
                _ = union_model(torch.cat([_x, _qv.expand(_x.shape[0], -1)], dim=-1))
        viscdf_query_audit.selected(
            r1_model.full_model, f"h2_{idx}", f"h2_{idx}", final_q, pts,
            int(hybrid.get("selected_sensor_id", -1)), hybrid.get("selected_joint_mask"), hybrid.get("selected_filter_receipt"),
        )
        t2 = time.perf_counter()
        q_after = count_audit_queries()

        on_q = c["online_selected_q_vis"]
        q_diff = float(np.max(np.abs(np.asarray(final_q) - np.asarray(on_q)))) if (on_q is not None and final_q is not None) else math.nan
        sensor_match = (int(hybrid.get("selected_sensor_id", -1)) == int(c["online_selected_sensor_id"]))
        acc_match = (bool(hybrid.get("accepted")) == bool(c["online_accepted"]))
        full_match = bool(acc_match and sensor_match and (not math.isfinite(q_diff) or q_diff <= 1e-3))

        return {
            "wall_ms": round((t2 - t0) * 1000.0, 2),
            "stage1_ms": round((t1 - t0) * 1000.0, 2),
            "hybrid_ms": round((t2 - t1) * 1000.0, 2),
            "n_queries": int(q_after - q_before),
            "n_attempts": len(hybrid.get("attempts") or []),
            "accepted": bool(hybrid.get("accepted")),
            "selected_sensor_id": int(hybrid.get("selected_sensor_id", -1)),
            "sensor_match": sensor_match,
            "acc_match": acc_match,
            "q_diff_rad": round(q_diff, 6) if math.isfinite(q_diff) else None,
            "full_match": full_match,
            "selected_by": (hybrid.get("task_rejoin") or {}).get("selected_by", ""),
        }

    # Warmup
    for i in range(min(3, len(calls))):
        replay_one(calls[i], i, exact_mode=True)

    exact_rows = []
    stub_rows = []
    for i, c in enumerate(calls):
        ex = replay_one(c, i, exact_mode=True)
        st = replay_one(c, i, exact_mode=False)
        on_ms = c["online_total_compute_ms"]
        ex["online_total_compute_ms"] = round(on_ms, 2)
        ex["online_w2_wall_ms"] = round(c["online_w2_wall_ms"], 2)
        ex["online_n_queries"] = c["online_w2_n_queries"]
        ex["online_n_attempts"] = c["online_n_attempts"]
        ex["online_corridor_wall_ms"] = c["online_corridor_wall_ms"]
        ex["ratio_total"] = round(on_ms / max(0.1, ex["wall_ms"]), 3)
        ex["ratio_w2"] = round(c["online_w2_wall_ms"] / max(0.1, ex["wall_ms"]), 3)
        ex["schedstat"] = c["schedstat"]
        exact_rows.append(ex)
        stub_rows.append(st)

    # Also measure E-core 16 replay of the same 32 exact calls to quantify E-core penalty directly
    os.sched_setaffinity(0, {16})
    ecore_ms = [replay_one(c, i, exact_mode=True)["wall_ms"] for i, c in enumerate(calls)]
    os.sched_setaffinity(0, {0})

    # Compute summary & 4-way gap decomposition on H1 (L1P) AND compare with S1 (L1)
    rats_tot = [r["ratio_total"] for r in exact_rows]
    rats_w2 = [r["ratio_w2"] for r in exact_rows]
    on_ms_all = [r["online_total_compute_ms"] for r in exact_rows]
    off_ms_all = [r["wall_ms"] for r in exact_rows]
    on_nq_all = [r["online_n_queries"] for r in exact_rows]
    ex_nq_all = [r["n_queries"] for r in exact_rows]
    st_nq_all = [r["n_queries"] for r in stub_rows]
    n_match = sum(1 for r in exact_rows if r["full_match"])
    n_acc_sensor = sum(1 for r in exact_rows if r["acc_match"] and r["sensor_match"])
    max_q_diff = max((r["q_diff_rad"] for r in exact_rows if r["q_diff_rad"] is not None and r["full_match"]), default=0.0)

    # Gap decomposition on H1 (L1P): excess = online_p50 - offline_exact_p50
    on_p50 = pct(on_ms_all, 50)
    off_p50 = pct(off_ms_all, 50)
    excess_h1 = max(1e-6, on_p50 - off_p50)
    # From H1 schedstat (all 32 calls have valid schedstat!):
    sc_valid = [r["schedstat"] for r in exact_rows if r["schedstat"].get("exec_tid") is not None]
    e_core_frac_h1 = float(np.mean([s["e_core_pct"] for s in sc_valid])) / 100.0 if sc_valid else 0.0
    # 1. E-core share of excess (0.0% in L1P since e_core=0.0%!)
    e_penalty_mult = pct(ecore_ms, 50) / max(0.1, off_p50) - 1.0  # ~1.05x extra time when on E-core
    gap_ecore_ms = off_p50 * e_core_frac_h1 * e_penalty_mult
    # 2. In-process wait (blocked_ms + corridor RPC wait) — note blocked_ms includes GIL/lock wait + RPC wait
    blk_ms_p50 = pct([s["blocked_ms"] for s in sc_valid], 50)
    rq_ms_p50 = pct([s["rq_ms"] for s in sc_valid], 50)
    corr_ms_p50 = pct([r["online_corridor_wall_ms"] for r in exact_rows], 50)
    # 3. Workload diff between online and exact offline replay (extra queries / attempts)
    on_nq_p50 = pct(on_nq_all, 50)
    ex_nq_p50 = pct(ex_nq_all, 50)
    st_nq_p50 = pct(st_nq_all, 50)
    workload_extra_ms = max(0.0, off_p50 * (on_nq_p50 - ex_nq_p50) / max(1.0, ex_nq_p50))
    # 4. Other (CPU runqueue wait + HT/all-core turbo slowdown + L3 cache contention + ROS/Python overhead)
    # Keep decomposition summing strictly to 100% of excess!
    inproc_wait_ms = min(excess_h1 - gap_ecore_ms, blk_ms_p50)
    workload_ms = min(excess_h1 - gap_ecore_ms - inproc_wait_ms, workload_extra_ms)
    other_ms = max(0.0, excess_h1 - gap_ecore_ms - inproc_wait_ms - workload_ms)

    decomp_h1 = {
        "online_p50_ms": round(on_p50, 2),
        "offline_exact_p50_ms": round(off_p50, 2),
        "excess_ms": round(excess_h1, 2),
        "e_core_ms": round(gap_ecore_ms, 2),
        "in_process_wait_ms": round(inproc_wait_ms, 2),
        "workload_ms": round(workload_ms, 2),
        "other_ms": round(other_ms, 2),
        "e_core_pct": round(100.0 * gap_ecore_ms / excess_h1, 1),
        "in_process_wait_pct": round(100.0 * inproc_wait_ms / excess_h1, 1),
        "workload_pct": round(100.0 * workload_ms / excess_h1, 1),
        "other_pct": round(100.0 * other_ms / excess_h1, 1),
        "other_breakdown_note": {
            "rq_ms_p50": round(rq_ms_p50, 2),
            "corridor_rpc_ms_p50": round(corr_ms_p50, 2),
            "cpu_ms_p50": round(pct([s["cpu_ms"] for s in sc_valid], 50), 2),
            "ht_allcore_cache_ipc_ms_est": round(max(0.0, other_ms - rq_ms_p50), 2),
        },
    }

    # Check mismatched calls in detail
    mismatches = [
        {
            "idx": i,
            "scene": calls[i]["scene"],
            "on_acc": calls[i]["online_accepted"],
            "off_acc": exact_rows[i]["accepted"],
            "on_sid": calls[i]["online_selected_sensor_id"],
            "off_sid": exact_rows[i]["selected_sensor_id"],
            "q_diff": exact_rows[i]["q_diff_rad"],
            "on_nq": exact_rows[i]["online_n_queries"],
            "off_nq": exact_rows[i]["n_queries"],
            "on_att": calls[i]["online_n_attempts"],
            "off_att": exact_rows[i]["n_attempts"],
            "on_selby": calls[i]["online_selected_by"],
            "off_selby": exact_rows[i]["selected_by"],
        }
        for i in range(len(calls)) if not exact_rows[i]["full_match"]
    ]

    summary = {
        "n_calls": len(calls),
        "online_total_p50_p95_ms": [round(pct(on_ms_all, 50), 2), round(pct(on_ms_all, 95), 2)],
        "online_w2_p50_p95_ms": [round(pct([r["online_w2_wall_ms"] for r in exact_rows], 50), 2), round(pct([r["online_w2_wall_ms"] for r in exact_rows], 95), 2)],
        "offline_exact_p50_p95_ms": [round(pct(off_ms_all, 50), 2), round(pct(off_ms_all, 95), 2)],
        "offline_ecore16_p50_p95_ms": [round(pct(ecore_ms, 50), 2), round(pct(ecore_ms, 95), 2)],
        "per_call_ratio_total_p50_p95": [round(pct(rats_tot, 50), 2), round(pct(rats_tot, 95), 2)],
        "per_call_ratio_w2_p50_p95": [round(pct(rats_w2, 50), 2), round(pct(rats_w2, 95), 2)],
        "output_match_strict": f"{n_match}/{len(calls)}",
        "output_match_acc_sensor": f"{n_acc_sensor}/{len(calls)}",
        "max_q_diff_matched_rad": max_q_diff,
        "mismatches": mismatches,
        "query_count_audit": {
            "online_nq_p50_p95": [round(on_nq_p50, 1), round(pct(on_nq_all, 95), 1)],
            "offline_exact_nq_p50_p95": [round(ex_nq_p50, 1), round(pct(ex_nq_all, 95), 1)],
            "offline_old_stub_nq_p50_p95": [round(st_nq_p50, 1), round(pct(st_nq_all, 95), 1)],
            "online_n_attempts_p50_mean": [round(pct([c["online_n_attempts"] for c in calls], 50), 1), round(float(np.mean([c["online_n_attempts"] for c in calls])), 2)],
            "offline_exact_n_attempts_p50_mean": [round(pct([r["n_attempts"] for r in exact_rows], 50), 1), round(float(np.mean([r["n_attempts"] for r in exact_rows])), 2)],
            "offline_stub_n_attempts_p50_mean": [round(pct([r["n_attempts"] for r in stub_rows], 50), 1), round(float(np.mean([r["n_attempts"] for r in stub_rows])), 2)],
            "online_union_q_p50": round(pct([c["online_w2_n_union_q"] for c in calls], 50), 1),
            "online_branch_q_p50": round(pct([c["online_w2_n_branch_q"] for c in calls], 50), 1),
        },
        "gap_decomposition_H1_L1P": decomp_h1,
        "per_call_rows": exact_rows,
    }
    shutil.rmtree(audit_dir, ignore_errors=True)
    (OUT_H2 / "H2_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_call_rows"}, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

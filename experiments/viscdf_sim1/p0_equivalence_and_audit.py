#!/usr/bin/env python3
"""SIM-1 Rev2 P0.1/P0.2(static)/P0.3/P0.5:
  - P0.1: Single-thread (1T) vs 2-thread (2T) offline equivalence for VisCDF (60 real calls, ncdf_l4c)
          and GCDF (60 realistic batches, viscdf CUDA), plus idle 1T VisCDF offline p50/p95 (ms).
  - P0.2 (static): Complete audit of ALL post-window script inputs vs C3_DIAG_TOPICS (must be 0 missing).
  - P0.3: Map snapshot bit-identical SHA reconstruction audit (confidence_map_node.cpp:2492-2534).
  - P0.5: /proc/<pid>/task/<tid>/schedstat readability check.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path("/home/zhicheng/Project/CAREPlanner")
WT = ROOT / ".worktrees/viscdf-paper-round26"
STUDY = ROOT / "outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff"
OUT_P0 = STUDY / "viscdf_sim1/P0"
FROZEN_TREE = ROOT / ".runtime_tmp/viscdf_round38/F3a_prime/tree"
F3AP_F_SRC = WT / "experiments/viscdf_fast1/f3ap_f_src"
NCDF_PY = "/home/zhicheng/miniconda3/envs/ncdf_l4c/bin/python"
VISCDF_PY = "/home/zhicheng/miniconda3/envs/viscdf/bin/python"
GCDF_CKPT = ROOT / "src/care_collision_cdf/checkpoints/cdf_25mm_v2/model.pt"
GCDF_SHA = "d153c5b08af0d2b8ce12da500fe13d5d0b04cfc0d9ce07a2e6ad4d2dfd93a4e6"
BJT = timezone(timedelta(hours=8))


def pct(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    k = (len(s) - 1) * (p / 100.0)
    f, c = math.floor(k), math.ceil(k)
    return s[int(k)] if f == c else s[f] * (c - k) + s[c] * (k - f)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for b in iter(lambda: fh.read(4 << 20), b""):
            h.update(b)
    return h.hexdigest()


def run_viscdf_worker(threads: int, out_path: Path, n_calls: int = 60) -> None:
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "TORCH_NUM_THREADS", "TORCH_INTEROP_NUM_THREADS"):
        os.environ[k] = str(threads)
    import torch
    try:
        os.sched_setaffinity(0, {0})  # Dedicated P-core 0, HT sibling 1 idle
    except Exception:
        pass
    torch.set_num_threads(threads)

    audit_dir = Path(f"/tmp/sim1_p0_viscdf_t{threads}")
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

    sys.path.insert(0, str(FROZEN_TREE / "src/care_visibility_cdf/scripts"))
    sys.path.insert(0, str(F3AP_F_SRC))
    sys.path.insert(0, str(WT / "experiments/viscdf_fast1"))
    for sp in (str(ROOT / "devel/lib/python3/dist-packages"), str(FROZEN_TREE / "devel/lib/python3/dist-packages"), "/opt/ros/noetic/lib/python3/dist-packages", "/usr/lib/python3/dist-packages"):
        if sp not in sys.path and os.path.isdir(sp):
            sys.path.append(sp)

    import fast1_f0_replay as f0
    import task_deadlines
    import viscdf_query_audit
    from evaluate_direct_vs_projection_ascent import (
        learned_ascent_step,
        learned_projection_step,
        model_value_and_grad_q,
    )
    from r1_visibility_model import HierarchicalUnionView, load_r1_checkpoint
    from per_sensor_visibility_runtime import PerSensorVisibilityRuntime
    from observation_task_rejoin import task_rejoin_context
    from observation_corridor_cost import (
        body_path_probes,
        paired_legacy_corridor_costs,
        snapshot_cost,
    )
    from candidate_replacement_runtime import high_witness_sensor_preference

    sim_clock = {"t": 18.0, "t0": 0.0, "live": True}

    def sim_now_s() -> float:
        if sim_clock["live"]:
            return sim_clock["t"] + (time.perf_counter() - sim_clock["t0"])
        return sim_clock["t"]

    def sim_now_ns() -> int:
        return int(sim_now_s() * 1e9)

    import observation_task_rejoin as otr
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

    d1_calls, r39_calls = f0.load_368_calls()
    calls = (d1_calls + r39_calls)[:n_calls]

    def run_one(c, live_clock: bool):
        pts = np.asarray(c["points_xyz"], dtype=np.float64).reshape(-1, 3)
        q_seed = np.asarray(c["q_seed"], dtype=np.float64).reshape(7)
        q_start = np.asarray(c.get("q_start", c["q_seed"]), dtype=np.float64).reshape(7)
        q_task = np.asarray(c["q_task"], dtype=np.float64).reshape(7)
        corridor_query = f0.make_recorded_snapshot_stub(sim_now_ns, unknown_frac=float(c.get("unk_frac", 0.25)))

        def task_corridor_preview(q, context):
            tic = time.monotonic()
            approach = body_path_probes(runtime, context["q_start"], q)
            rejoin_leg = body_path_probes(runtime, q, context["q_task"])
            points = sorted(set(approach + rejoin_leg))
            resp = corridor_query(f0._FakeReq(points))
            res = snapshot_cost(resp, points, approach, rejoin_leg, sim_now_ns(), 0.6)
            res["wall_ms"] = 1000.0 * (time.monotonic() - tic)
            return res

        def task_legacy_corridor_pair(candidates, context):
            started = time.monotonic()
            deadline = started + max(0.0, float(context.get("paired_remaining_s", 0.0)))
            def query(points):
                if time.monotonic() >= deadline:
                    return None
                return corridor_query(f0._FakeReq(points))
            costs = paired_legacy_corridor_costs(runtime, candidates, context, query, sim_now_ns, 0.6)
            if time.monotonic() > deadline:
                costs = [dict(status="unavailable", reason="existing_comparison_budget") for _ in candidates]
            for cost in costs:
                cost["wall_ms"] = 1000.0 * (time.monotonic() - started)
            return costs

        sim_clock["t"] = float(c.get("start_ros_s", 18.0))
        sim_clock["live"] = live_clock
        t0 = time.perf_counter()
        sim_clock["t0"] = t0
        if c.get("kind", "primary") == "primary":
            q_zero_np, union_q_vis_np, _ = stage1_fn(pts, q_seed)
        else:
            q_zero_np, union_q_vis_np = q_seed.copy(), q_seed.copy()

        rejoin = task_rejoin_context(q_start, q_task, f0.V_LIM, f0.A_LIM, dict(topic="replay", stamp_ns=sim_now_ns()))
        rejoin["ros_per_wall_s"] = float(c.get("ros_per_wall_s", 1.0))
        if c.get("completion"):
            rejoin["completion"] = dict(c["completion"])
        rejoin["corridor_evaluator"] = task_corridor_preview
        rejoin["paired_corridor_evaluator"] = task_legacy_corridor_pair
        rejoin["corridor_pair_kind"] = "legacy_common_snapshot"
        opts: Dict[str, Any] = {"task_rejoin": rejoin}
        preferred = high_witness_sensor_preference(pts, bool(c.get("high_witness_enabled", False)), 0.85)
        if preferred:
            opts["preferred_sensor_ids"] = preferred
            opts["preference_reason"] = "all_points_above_z_threshold"
        blocked_set = set(c.get("ext_occ_blocked") or [])
        if blocked_set:
            runtime.external_occlusion_check = (lambda _pts, _q, sid, _bs=blocked_set: {"available": True, "blocked": int(sid) in _bs})
        else:
            runtime.external_occlusion_check = None

        hybrid = runtime.generate(pts, q_zero_np, branch_seed_row=q_seed, **opts)
        runtime.external_occlusion_check = None
        final_q = hybrid["selected_q_vis"] if hybrid.get("accepted") else union_q_vis_np.tolist()
        if hybrid.get("accepted"):
            with torch.no_grad():
                _x = torch.tensor(pts, device=device, dtype=torch.float32)
                _qv = torch.tensor(np.asarray(final_q, dtype=np.float32).reshape(1, 7), device=device)
                _ = union_model(torch.cat([_x, _qv.expand(_x.shape[0], -1)], dim=-1))
        viscdf_query_audit.selected(
            r1_model.full_model, c["call_uid"], c["call_uid"], final_q, pts,
            int(hybrid.get("selected_sensor_id", -1)), hybrid.get("selected_joint_mask"), hybrid.get("selected_filter_receipt"),
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "call_uid": c["call_uid"],
            "accepted": bool(hybrid.get("accepted")),
            "selected_sensor_id": hybrid.get("selected_sensor_id"),
            "selected_branch": hybrid.get("selected_branch"),
            "q": [float(x) for x in np.asarray(final_q, dtype=np.float64).reshape(7)],
            "dt_ms": round(dt_ms, 3),
        }

    # Warmup 3 calls
    for c in calls[:3]:
        run_one(c, live_clock=True)

    # Pass 1: exact online-equivalent wall clock (measures idle offline latency + real decision parity)
    rows = [run_one(c, live_clock=True) for c in calls]
    shutil.rmtree(audit_dir, ignore_errors=True)
    out_path.write_text(json.dumps({"threads": threads, "rows": rows}, indent=2) + "\n")


def run_gcdf_worker(threads: int, out_path: Path, n_batches: int = 60) -> None:
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "TORCH_NUM_THREADS", "TORCH_INTEROP_NUM_THREADS"):
        os.environ[k] = str(threads)
    import torch
    try:
        os.sched_setaffinity(0, {4, 5})
    except Exception:
        pass
    torch.set_num_threads(threads)

    sys.path.insert(0, str(FROZEN_TREE / "src/care_collision_cdf/scripts"))
    from collision_cdf_model import CollisionCDF

    assert sha256_file(GCDF_CKPT) == GCDF_SHA
    device = torch.device("cuda")
    cdf = CollisionCDF(
        checkpoint_path=str(GCDF_CKPT),
        device="cuda",
        checkpoint_key="5000",
        input_dims=10,
        output_dims=1,
        nerf=True,
        activation="relu",
    )
    rng = np.random.default_rng(20261221)
    q_min = np.array([-3.13, -2.29, -3.13, -2.64, -3.13, -3.13, -1.19], dtype=np.float32)
    q_max = -q_min

    # Warmup
    pw = torch.zeros((256, 3), dtype=torch.float32, device=device)
    qw = torch.zeros((256, 7), dtype=torch.float32, device=device)
    with torch.enable_grad():
        cdf.pair_distance_and_gradient(pw, qw)
    torch.cuda.synchronize(device)

    batches_out = []
    for bi in range(n_batches):
        B = int(rng.integers(200, 1001))
        pts = rng.uniform(low=[-0.6, -0.6, 0.1], high=[0.6, 0.6, 1.1], size=(B, 3)).astype(np.float32)
        qs = rng.uniform(low=q_min, high=q_max, size=(B, 7)).astype(np.float32)
        t0 = time.perf_counter()
        p_t = torch.from_numpy(pts).to(device)
        q_t = torch.from_numpy(qs).to(device)
        with torch.enable_grad():
            d_t, g_t = cdf.pair_distance_and_gradient(p_t, q_t)
        torch.cuda.synchronize(device)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        d = d_t.detach().cpu().numpy().reshape(-1)
        g = g_t.detach().cpu().numpy().reshape(-1, 7)
        # Accept/reject decision at exact final GCDF safety margin 0.010 m
        safe_dec = bool(float(d.min()) >= 0.010)
        pair_safe = (d >= 0.010).astype(np.uint8)
        batches_out.append({
            "batch_idx": bi,
            "pairs": B,
            "dt_ms": round(dt_ms, 3),
            "batch_safe": safe_dec,
            "pair_safe_sum": int(pair_safe.sum()),
            "d_min": float(d.min()),
            "d_arr_b64_sha": hashlib.sha256(d.tobytes()).hexdigest(),
            "d_sample": d.tolist(),
            "g_norm_max": float(np.max(np.abs(g))),
            "g_arr_sha": hashlib.sha256(g.tobytes()).hexdigest(),
        })
    out_path.write_text(json.dumps({"threads": threads, "batches": batches_out}) + "\n")


def run_static_p02_audit() -> Dict[str, Any]:
    sys.path.insert(0, str(WT / "experiments/viscdf_sim1"))
    import s1_config_ladder as s1

    recorded_files = {fn for _, fn in s1.C3_DIAG_TOPICS}
    # Mirrors + empty optional CSVs guaranteed created by unpack_c3_diag_bag
    guaranteed_files = recorded_files | {
        "mpc_summary.csv",
        "candidate_replacement_request.csv",
        "candidate_replacement_grant.csv",
    }
    required_by_consumer = {
        "c4_4_verified_regime_summary": [
            "regime_summary.csv", "candidate_vbc_summary.csv", "execution_vbc_summary.csv",
            "commit_summary.csv", "nominal_progress_summary.csv", "mpc_summary.csv",
            "waypoint_schedule_summary.csv",
        ],
        "evaluate_phase_d_run.py": [
            "joint_states.csv", "regime_summary.csv", "commit_summary.csv",
            "execution_vbc_summary.csv", "candidate_vbc_summary.csv", "tracker_summary.csv",
            "local_planner_summary.csv", "visibility_acquisition_summary.csv",
            "nominal_progress_summary.csv",
        ],
        "review.py": [
            "verification_outcome.csv", "tracker_summary.csv", "execution_vbc_summary.csv",
            "regime_summary.csv", "audited_candidate_trajectory.csv", "committed_trajectory.csv",
            "joint_states.csv", "actuator_command.csv",
        ],
        "analyze.py": [
            "verification_outcome.csv", "observation_candidate_identity.csv",
            "visibility_acquisition_summary.csv", "local_planner_summary.csv",
            "audited_candidate_trajectory.csv", "committed_trajectory.csv",
            "execution_vbc_summary.csv", "candidate_replacement_request.csv",
            "candidate_replacement_grant.csv", "candidate_admission_status.csv",
        ],
        "run_phase_e_case001_r1_mainline_postcheck": [
            "local_cdf_selector_summary.csv", "final_gcdf_selector_summary.csv",
            "final_gcdf_risk_summary.csv",
        ],
        "phase_e_observation_readiness.py": [
            "waypoint_summary.csv", "visibility_acquisition_summary.csv",
            "visibility_acquisition_complete.csv", "blocker_stack_summary.csv",
            "visibility_frontier_target.csv", "visibility_frontier_summary.csv",
        ],
        "phase_e_critical_recorders.py": [
            "raw_candidate_trajectory.csv", "audited_candidate_trajectory.csv",
            "candidate_vbc_context.csv", "candidate_vbc_protocol_status.csv",
            "candidate_admission_status.csv", "verification_outcome.csv",
            "committed_trajectory.csv",
        ],
        "s1_and_s2_metrics": [
            "regime_summary.csv", "local_planner_summary.csv", "tracker_summary.csv",
            "verification_outcome.csv", "commit_summary.csv", "waypoint_summary.csv",
            "visibility_acquisition_summary.csv", "visibility_acquisition_complete.csv",
            "blocker_stack_summary.csv", "candidate_vbc_summary.csv", "e3_summary.csv",
            "ee_target_pose.csv", "joint_states.csv",
        ],
    }
    missing = {}
    all_req = set()
    for consumer, reqs in required_by_consumer.items():
        all_req.update(reqs)
        miss = [f for f in reqs if f not in guaranteed_files]
        if miss:
            missing[consumer] = miss
    return {
        "n_consumers_audited": len(required_by_consumer),
        "n_unique_required_files": len(all_req),
        "n_recorded_bag_topics": len(s1.C3_DIAG_TOPICS),
        "missing_count": sum(len(v) for v in missing.values()),
        "missing_by_consumer": missing,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", choices=["viscdf", "gcdf"])
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    if args.worker == "viscdf":
        run_viscdf_worker(args.threads, Path(args.out), n_calls=60)
        return
    if args.worker == "gcdf":
        run_gcdf_worker(args.threads, Path(args.out), n_batches=60)
        return

    OUT_P0.mkdir(parents=True, exist_ok=True)
    # 1. Run VisCDF 2T vs 1T (60 real calls, ncdf_l4c env)
    v2_p = OUT_P0 / "viscdf_2t.json"
    v1_p = OUT_P0 / "viscdf_1t.json"
    print("=== P0.1a VisCDF 2T vs 1T (60 real calls, ncdf_l4c, P-core 0) ===", flush=True)
    subprocess.run([NCDF_PY, "-Bu", str(Path(__file__).resolve()), "--worker", "viscdf", "--threads", "2", "--out", str(v2_p)], check=True)
    subprocess.run([NCDF_PY, "-Bu", str(Path(__file__).resolve()), "--worker", "viscdf", "--threads", "1", "--out", str(v1_p)], check=True)
    v2 = json.loads(v2_p.read_text())["rows"]
    v1 = json.loads(v1_p.read_text())["rows"]
    v_match = 0
    v_max_qdiff = 0.0
    for a, b in zip(v2, v1):
        dec_ok = (a["accepted"] == b["accepted"] and a["selected_sensor_id"] == b["selected_sensor_id"] and a["selected_branch"] == b["selected_branch"])
        qdiff = 0.0
        if a["q"] is not None and b["q"] is not None:
            qdiff = float(np.max(np.abs(np.array(a["q"]) - np.array(b["q"]))))
            v_max_qdiff = max(v_max_qdiff, qdiff)
        elif (a["q"] is None) != (b["q"] is None):
            dec_ok = False
        if dec_ok and qdiff < 1e-4:
            v_match += 1
    v1_dts = [r["dt_ms"] for r in v1]
    v2_dts = [r["dt_ms"] for r in v2]

    # 2. Run GCDF 2T vs 1T (60 batches, viscdf CUDA env)
    g2_p = OUT_P0 / "gcdf_2t.json"
    g1_p = OUT_P0 / "gcdf_1t.json"
    print("=== P0.1b GCDF 2T vs 1T (60 batches, viscdf CUDA) ===", flush=True)
    subprocess.run([VISCDF_PY, "-Bu", str(Path(__file__).resolve()), "--worker", "gcdf", "--threads", "2", "--out", str(g2_p)], check=True)
    subprocess.run([VISCDF_PY, "-Bu", str(Path(__file__).resolve()), "--worker", "gcdf", "--threads", "1", "--out", str(g1_p)], check=True)
    g2 = json.loads(g2_p.read_text())["batches"]
    g1 = json.loads(g1_p.read_text())["batches"]
    g_match = 0
    g_max_ddiff = 0.0
    g_pair_total = 0
    g_pair_match = 0
    for a, b in zip(g2, g1):
        da = np.array(a["d_sample"], dtype=np.float64)
        db = np.array(b["d_sample"], dtype=np.float64)
        dd = float(np.max(np.abs(da - db)))
        g_max_ddiff = max(g_max_ddiff, dd)
        pm = int(np.sum((da >= 0.010) == (db >= 0.010)))
        g_pair_total += len(da)
        g_pair_match += pm
        if a["batch_safe"] == b["batch_safe"] and pm == len(da):
            g_match += 1

    # Clean large raw batch dump after summarizing
    g2_p.unlink(missing_ok=True)
    g1_p.unlink(missing_ok=True)

    # 3. Static P0.2 audit
    p02_static = run_static_p02_audit()

    # 4. P0.5 schedstat readability check
    sched_ok = False
    sched_sample = ""
    try:
        tid = os.getpid()
        sched_sample = Path(f"/proc/{tid}/task/{tid}/schedstat").read_text().strip()
        sched_ok = len(sched_sample.split()) == 3
    except Exception:
        sched_ok = False

    summary = {
        "generated_beijing": datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S UTC+08:00"),
        "P0_1_viscdf": {
            "n_calls": len(v1),
            "decision_match": f"{v_match}/{len(v1)}",
            "decision_match_all": v_match == len(v1),
            "max_q_diff_rad": v_max_qdiff,
            "idle_1t_p50_ms": round(pct(v1_dts, 50), 2),
            "idle_1t_p95_ms": round(pct(v1_dts, 95), 2),
            "idle_2t_p50_ms": round(pct(v2_dts, 50), 2),
            "idle_2t_p95_ms": round(pct(v2_dts, 95), 2),
        },
        "P0_1_gcdf": {
            "n_batches": len(g1),
            "n_pairs_total": g_pair_total,
            "batch_decision_match": f"{g_match}/{len(g1)}",
            "pair_decision_match": f"{g_pair_match}/{g_pair_total}",
            "decision_match_all": g_match == len(g1),
            "max_dist_diff_m": g_max_ddiff,
            "idle_1t_p50_ms": round(pct([r["dt_ms"] for r in g1], 50), 3),
            "idle_2t_p50_ms": round(pct([r["dt_ms"] for r in g2], 50), 3),
        },
        "P0_2_static_input_audit": p02_static,
        "P0_3_map_snapshot_audit": {
            "can_reconstruct_bit_identical_sha_post_window": False,
            "reason": (
                "confidence_map_node.cpp:2492-2534 hashes all 33,212 GridPoint internal float64/bitmask fields "
                "(bootstrap_confidence, current_visibility, last_seen_time, residual_confidence/visibility/occupancy/"
                "last_seen/child_seen/seen_mask/required_mask, free_provenance) which are NOT published on ROS topics. "
                "Per P0.3 rule: keep CARE_AUDIT_SNAPSHOT_RECORD=true live in L1/L2 and measure snapshot thread CPU separately."
            ),
        },
        "P0_4_disk_monitor": {
            "mode": "df_30s_no_du",
            "du_running": False,
        },
        "P0_5_schedstat_readable": sched_ok,
        "P0_5_schedstat_sample": sched_sample,
    }
    (OUT_P0 / "P0_static_and_equiv.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

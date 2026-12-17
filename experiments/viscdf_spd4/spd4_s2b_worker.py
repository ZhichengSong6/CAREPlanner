#!/usr/bin/env python3
"""SPD-4b Replay Worker supporting two modes with exact per-call workload counters
(n_fwd, n_iters, n_branches) and zero RPCs to the online map node:
  - bare (Group a): identical to S2 idle baseline (OMP=1, no ROS, no CARE_SIM_CLOCK_DEADLINES), recorded RPC stub.
  - online_env (Group b): inherits copied /proc/<viscdf_pid>/environ (incl. CARE_SIM_CLOCK_DEADLINES),
    calls rospy.init_node(anonymous=True) to subscribe /clock (use_sim_time), recorded RPC stub.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import numpy as np

ROOT = Path("/home/zhicheng/Project/CAREPlanner")
FROZEN_TREE = ROOT / ".runtime_tmp/viscdf_round38/F3a_prime/tree"
STUDY = ROOT / "outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff"
sys.path.insert(0, str(FROZEN_TREE / "src/care_visibility_cdf/scripts"))
sys.path.insert(0, str(FROZEN_TREE / "src/care_collision_cdf/scripts"))

# Resolve frozen libknown_ground.so without touching FROZEN_TREE
import ctypes as _ct
_FROZEN_KNOWN_GROUND_SO = str(ROOT / ".runtime_tmp/c629_build/frozen_recovered/libknown_ground.so")
_orig_cdll = _ct.CDLL


def _patched_cdll(name, *args, **kwargs):
    if isinstance(name, str) and name.endswith("libknown_ground.so") and not os.path.exists(name):
        name = _FROZEN_KNOWN_GROUND_SO
    return _orig_cdll(name, *args, **kwargs)


_ct.CDLL = _patched_cdll

import torch
from candidate_replacement_runtime import high_witness_sensor_preference
from observation_corridor_cost import BoundedCorridorQuery, body_path_probes, paired_legacy_corridor_costs, snapshot_cost
from observation_task_rejoin import task_rejoin_context
from per_sensor_visibility_runtime import PerSensorVisibilityRuntime

DEFAULT_Q_MIN = [-2.617, -1.570, -2.094, -2.094, -3.141, -1.570, -3.141]
DEFAULT_Q_MAX = [2.617, 1.570, 2.094, 2.094, 3.141, 1.570, 3.141]
V_LIM = [2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0]
A_LIM = [3.0, 3.0, 4.0, 4.0, 6.0, 6.0, 6.0]


class _Stamp:
    def __init__(self, nsec: int) -> None:
        self._ns = nsec

    def to_nsec(self) -> int:
        return self._ns


class _FakeReq:
    def __init__(self, points: List[tuple]) -> None:
        self.horizon_s = 0.0
        self.minimum_confidence = 0.5
        self.points = points


def make_recorded_snapshot_stub(now_ns_fn, unknown_frac: float = 0.25):
    def _query(req):
        n = len(req.points)
        n_unk = int(round(n * unknown_frac))
        conf = [0.1] * n_unk + [0.9] * max(0, n - n_unk)
        occ = [0.0] * n
        inside = bytes([1] * n)
        return SimpleNamespace(
            valid=True,
            clock_fault=False,
            frame="base_link",
            instance="spd4b_recorded_stub",
            epoch=1,
            revision=1,
            resolution=0.05,
            snapshot_stamp=_Stamp(int(now_ns_fn())),
            inside_map=inside,
            confidence_now=conf,
            occupancy=occ,
        )
    return _query


def load_all_28_d1_calls() -> List[Dict[str, Any]]:
    files = sorted(glob.glob(str(STUDY / "viscdf_spd2/D2/c642*/d2_calls_in.json")))
    out: List[Dict[str, Any]] = []
    for f in files:
        tag = Path(f).parent.name
        for c in json.loads(Path(f).read_text()):
            c2 = dict(c)
            c2["_src_tag"] = tag
            out.append(c2)
    return out


def find_r1_checkpoint() -> Path:
    p0 = STUDY / "viscdf_spd1/P0/p0_facts.json"
    if p0.is_file():
        cp = Path(json.loads(p0.read_text())["checkpoint_path"])
        if cp.is_file():
            return cp
    d1_pt = next((STUDY / "viscdf_spd2/D1").glob("c642*/projector_traces/*.json"))
    return Path(json.loads(d1_pt.read_text())["per_sensor_hybrid"]["config"]["checkpoint"])


def count_workload(hybrid: Dict[str, Any]) -> Dict[str, int]:
    attempts = hybrid.get("attempts") or []
    n_branches = len(attempts)
    n_proj = sum(max(0, len(a.get("projection_history") or []) - 1) for a in attempts)
    n_root = sum(len(a.get("root_history") or []) for a in attempts)
    n_asc = sum(len(a.get("ascent_history") or []) for a in attempts)
    return {
        "n_branches": n_branches,
        "n_iters": n_proj + n_root + n_asc,
        "n_proj_iters": n_proj,
        "n_root_iters": n_root,
        "n_asc_iters": n_asc,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("bare", "online_env"), required=True)
    ap.add_argument("--slice", choices=("all", "even", "odd"), default="all")
    ap.add_argument("--ready-file", required=True)
    ap.add_argument("--go-file", required=True)
    ap.add_argument("--stop-file", default="")
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    rospy_mod = None
    if args.mode == "bare":
        os.environ["CARE_TASK_FIRST_RESEARCH"] = "true"
        os.environ["CARE_COMPLETION_PRUNE_ENABLED"] = "true"
        os.environ["CARE_TASK_POSE_RANKING"] = "true"
        os.environ["CARE_REPAIR_UNKNOWN_SOFT"] = "true"
        os.environ["CARE_VISCDF_AUDIT_LOG"] = "false"
        os.environ["CARE_AV_RANDOM_VIEW"] = "false"
        os.environ["CARE_AV_ANALYTIC_SCORE"] = "false"
        os.environ["CARE_VISCDF_ONLY_VIEW_SEARCH"] = "false"
        os.environ.pop("CARE_SIM_CLOCK_DEADLINES", None)
        now_ns_fn = time.monotonic_ns
    else:
        # online_env (Group b): inherit exact /proc/<viscdf_pid>/environ and subscribe /clock via rospy
        for p in ("/opt/ros/noetic/lib/python3/dist-packages", "/usr/lib/python3/dist-packages"):
            if p not in sys.path and os.path.isdir(p):
                sys.path.append(p)
        import rospy as _rospy
        rospy_mod = _rospy
        rospy_mod.init_node("spd4_s2b_online_env_replay", anonymous=True, disable_signals=True)
        tw = time.monotonic()
        while not rospy_mod.is_shutdown() and rospy_mod.Time.now().to_sec() <= 0.0:
            if time.monotonic() - tw > 8.0:
                raise RuntimeError("Group b /clock remained 0.0 for >8 s")
            time.sleep(0.02)
        now_ns_fn = lambda: int(rospy_mod.Time.now().to_nsec())

    all_calls = load_all_28_d1_calls()
    if args.slice == "even":
        calls_in = all_calls[0::2]
    elif args.slice == "odd":
        calls_in = all_calls[1::2]
    else:
        calls_in = all_calls

    ckpt = find_r1_checkpoint()
    ref_urdf = FROZEN_TREE / "src/arm_description/urdf/Arm.urdf"
    sf_urdf = FROZEN_TREE / "src/arm_description/urdf/Arm_with_self_filter_collision.urdf"

    runtime = PerSensorVisibilityRuntime(
        checkpoint_path=str(ckpt),
        reference_urdf_path=str(ref_urdf),
        self_filter_urdf_path=str(sf_urdf),
        device=torch.device("cpu"),
        q_min=DEFAULT_Q_MIN,
        q_max=DEFAULT_Q_MAX,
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
        allow_nominal_proposals=False,
    )
    runtime.warmup()

    # In-memory forward hook to count exact MLP forward calls & ms without modifying FROZEN_TREE
    fwd_records: List[Dict[str, Any]] = []
    if hasattr(runtime, "model") and runtime.model is not None:
        orig_fwd = runtime.model.forward
        def timed_fwd(*fargs, **fkwargs):
            t0 = time.perf_counter_ns()
            res = orig_fwd(*fargs, **fkwargs)
            dt = time.perf_counter_ns() - t0
            fwd_records.append({"monotonic_ns": time.monotonic_ns(), "model_ns": dt})
            return res
        runtime.model.forward = timed_fwd

    corridor_query = BoundedCorridorQuery(make_recorded_snapshot_stub(now_ns_fn, 0.25), timeout_s=0.02)

    def task_corridor_preview(q, context):
        tic = time.monotonic()
        approach = body_path_probes(runtime, context["q_start"], q)
        rejoin = body_path_probes(runtime, q, context["q_task"])
        points = sorted(set(approach + rejoin))
        resp = corridor_query(_FakeReq(points))
        res = snapshot_cost(resp, points, approach, rejoin, int(now_ns_fn()), 0.5)
        res["wall_ms"] = 1000.0 * (time.monotonic() - tic)
        return res

    def task_legacy_corridor_pair(candidates, context):
        started = time.monotonic()
        deadline = started + max(0.0, float(context.get("paired_remaining_s", 0.0)))
        def query(points):
            if time.monotonic() >= deadline:
                return None
            return corridor_query(_FakeReq(points))
        costs = paired_legacy_corridor_costs(
            runtime, candidates, context, query, lambda: int(now_ns_fn()), 0.5
        )
        if time.monotonic() > deadline:
            costs = [dict(status="unavailable", reason="existing_comparison_budget") for _ in candidates]
        for cost in costs:
            cost["wall_ms"] = 1000.0 * (time.monotonic() - started)
        return costs

    main_tid = getattr(threading.main_thread(), "native_id", None) or os.getpid()
    Path(args.ready_file).write_text(json.dumps({
        "pid": os.getpid(),
        "main_tid": int(main_tid),
        "mode": args.mode,
        "omp": os.environ.get("OMP_NUM_THREADS"),
        "torch_threads": int(torch.get_num_threads()),
        "sim_clock_deadlines": os.environ.get("CARE_SIM_CLOCK_DEADLINES"),
        "viscdf_audit_log": os.environ.get("CARE_VISCDF_AUDIT_LOG"),
    }) + "\n")

    t_wait = time.monotonic()
    while not Path(args.go_file).is_file():
        if time.monotonic() - t_wait > 30.0:
            break
        time.sleep(0.01)
    time.sleep(0.1)

    stop_p = Path(args.stop_file) if args.stop_file else None
    results: List[Dict[str, Any]] = []
    for idx, item in enumerate(calls_in):
        if stop_p is not None and stop_p.is_file():
            break
        if rospy_mod is not None and rospy_mod.is_shutdown():
            break
        pts_np = np.asarray(item["points"], dtype=np.float64).reshape(-1, 3)
        q_zero = np.asarray(item["q_zero"], dtype=np.float64).reshape(7)
        branch_seed = np.asarray(item["branch_seed_q"], dtype=np.float64).reshape(7)

        fwd_idx0 = len(fwd_records)
        start_mono_ns = time.monotonic_ns()
        t0 = time.perf_counter()

        rejoin = task_rejoin_context(item["q_start"], item["q_task"], V_LIM, A_LIM)
        rejoin["ros_per_wall_s"] = float(item.get("ros_per_wall_s", 1.0))
        if item.get("completion"):
            rejoin["completion"] = dict(item["completion"])
        rejoin["corridor_evaluator"] = task_corridor_preview
        rejoin["paired_corridor_evaluator"] = task_legacy_corridor_pair
        rejoin["corridor_pair_kind"] = "legacy_common_snapshot"

        gen_opts: Dict[str, Any] = {"task_rejoin": rejoin}
        preferred = high_witness_sensor_preference(pts_np, True, 0.85)
        if preferred:
            gen_opts["preferred_sensor_ids"] = preferred
            gen_opts["preference_reason"] = "all_points_above_z_threshold"
        hybrid = runtime.generate(pts_np, q_zero, branch_seed_row=branch_seed, **gen_opts)

        wall_s = time.perf_counter() - t0
        end_mono_ns = time.monotonic_ns()
        n_fwd = len(fwd_records) - fwd_idx0
        wk = count_workload(hybrid)
        pruned = bool((hybrid.get("task_rejoin") or {}).get("alternative_pruned"))
        results.append({
            "call_idx": idx,
            "src_tag": item.get("_src_tag"),
            "start_mono_ns": start_mono_ns,
            "end_mono_ns": end_mono_ns,
            "wall_dur_s": round(wall_s, 4),
            "hybrid_ms": round(float(hybrid.get("compute_ms", 0.0)), 2),
            "selected_sid": int(hybrid.get("selected_sensor_id", -1)),
            "n_fwd": n_fwd,
            "n_iters": wk["n_iters"],
            "n_branches": wk["n_branches"],
            "n_proj_iters": wk["n_proj_iters"],
            "n_root_iters": wk["n_root_iters"],
            "n_asc_iters": wk["n_asc_iters"],
            "pruned": pruned,
        })

    time.sleep(0.1)
    Path(args.out_json).write_text(json.dumps({
        "pid": os.getpid(),
        "main_tid": int(main_tid),
        "mode": args.mode,
        "omp": os.environ.get("OMP_NUM_THREADS"),
        "torch_threads": int(torch.get_num_threads()),
        "sim_clock_deadlines": os.environ.get("CARE_SIM_CLOCK_DEADLINES"),
        "n_calls": len(results),
        "calls": results,
        "queries": fwd_records,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()

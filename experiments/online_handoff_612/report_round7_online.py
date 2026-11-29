"""Join finalized round-seven physical windows with native timing, safety and goal evidence."""

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime
import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile

import numpy as np

from brake_start_trials import MODEL, STUDY, read
from calibrate_tracking_envelope import save_json, sha
from replacement_timing import measure as measure_grant, set_grant_metrics
from run_baseline import verify_calibration_controller
from score_hard_floor import HARD_FLOOR_M, reserve_entries
from slow_motion_attribution import write_csv

W = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(W / "src/egocentric_arm_planner/scripts"))
from unified_margin import JOINTS, UnifiedMargin, UnsupportedSpeed


PATTERN = re.compile(r"c617(b[a-z]*|g2?[a-z]*)(clutter|empty)([123])(?:[a-z]*|retry[1-9][0-9]*)$")
PARTS = ("hold_s", "executing_slow_s", "executing_tracking_lag_s", "missing_evidence_s")
CLEAN_REPEATS = {("baseline", "clutter", 1), ("baseline", "empty", 1), ("g2", "clutter", 1)}


def parse_tag(t):
    m = PATTERN.fullmatch(t)
    return (
        ("baseline" if m[1].startswith("b") else "g2", m[2], int(m[3])) if m else None
    )


def compact(v):
    return (
        json.dumps(v, ensure_ascii=False, separators=(",", ":"))
        if isinstance(v, (dict, list, tuple))
        else v
    )


def table(path, rows, empty=()):
    if rows:
        write_csv(path, [{k: compact(v) for k, v in x.items()} for x in rows])
        return
    with path.open("w", newline="") as f:
        csv.writer(f).writerow(empty)


def selection_info(receipt):
    if receipt["status"] == "RUNNING":
        return "pending", "task launcher still running"
    if receipt["status"] != "COMPLETE":
        return "excluded", str(receipt.get("error", receipt["status"])).split("\n")[0][
            :450
        ]
    result = receipt.get("result", {})
    w = result.get("benchmark_window", {})
    if (
        not result.get("valid_window")
        or not w.get("valid")
        or not w.get("arm_token")
        or w.get("end_ros_ns", 0) <= w.get("start_ros_ns", 0)
    ):
        return "excluded", "No complete armed physical task interval"
    try:
        verify_calibration_controller(receipt)
    except (ValueError, KeyError, TypeError) as e:
        return "excluded", str(e)
    app = w["actuator_readiness"].get("controller_application", {})
    if not (
        app.get("ready") and app.get("mode") == 1 and app.get("clock_fault") is False
    ):
        return (
            "excluded",
            "Missing native TRACKING/clock-fault-free physical readiness before arm",
        )
    if not 0 < app.get("check_ros_ns", 0) <= w["start_ros_ns"]:
        return "excluded", "Native readiness check did not precede the physical arm"
    return "eligible", "physical actuator verified ready before arm"


def archive(case, tag):
    found = list((case / "baseline/fixed/runtime").glob("*live_" + tag + ".zip"))
    return found[0] if len(found) == 1 else None


def actuator_evidence(z, win):
    name = "run/actuator_watchdog_state.csv"
    if name not in z.namelist():
        return dict(observed=False, reason="Missing original controller state")
    with z.open(name) as f:
        rows = csv.DictReader(
            line.decode()
            for line in f
            if line.startswith(b"%time") or line[:1].isdigit()
        )
        latest = None
        modes = Counter()
        faults = Counter()
        n = 0
        for row in rows:
            stamp = int(row["field.header.stamp"])
            item = dict(
                stamp_ns=stamp,
                mode=int(row["field.mode"]),
                clock_fault=row["field.clock_fault"].lower() in ("1", "true"),
                fault_stamp_ns=int(row["field.fault_stamp"]),
            )
            if stamp <= win["start_ros_ns"]:
                latest = item
            if win["start_ros_ns"] <= stamp <= win["end_ros_ns"]:
                n += 1
                modes[item["mode"]] += 1
                if item["fault_stamp_ns"]:
                    faults[item["fault_stamp_ns"]] += 1
    return dict(
        observed=n > 0,
        samples=n,
        last_native_at_or_before_arm=latest,
        mode_counts=dict(modes),
        fault_stamp_counts=dict(faults),
    )


def retain_raw_refusals(live, kept, tag, dest):
    """Add source-authentic negative wire receipts to an already sealed core archive."""
    native = Path("baseline/fixed/runtime/outputs/cdf_model_ab") / (tag + "_ros_logs")
    marker = b"[MONITOR_REFUSAL] action=raw_not_resubmitted "
    proof = dest / "native_refusals" / (tag + ".json")
    if proof.is_file():
        return read(proof)

    def lines(root):
        original = {}
        tags = {}
        for f in sorted(root.glob("*/rosout.log*")):
            if f.parent.name == "latest" or not f.is_file():
                continue
            matches = {
                line
                for line in f.open("rb")
                if marker in line and b"] [topics: " in line
            }
            if matches:
                original[f.name + ":" + f.parent.name] = sha(f)
                tags.update({v: True for v in matches})
        return original, set(tags)

    if not (kept / native).is_dir() or not (live / native).is_dir():
        return None
    source, actual = lines(live / native)
    _, archived = lines(kept / native)
    if not archived <= actual:
        raise ValueError(
            "Retained raw-withheld events are absent from original ROS logs"
        )
    absent = actual - archived
    extension = None
    if absent:
        extension = kept / native / "retained-extra/rosout.log"
        extension.parent.mkdir(parents=True, exist_ok=True)
        if extension.exists():
            raise ValueError(
                "Existing suspension supplement must be verified before replacement"
            )
        extension.write_bytes(b"".join(sorted(absent)))
    row = dict(
        tag=tag,
        original_ros_sha256=source,
        negative_publication_rows=len(actual),
        added_raw_lines=len(absent),
        core_manifest_sha256=sha(kept / "round2_evidence.json"),
        added_path=str(extension.relative_to(kept)) if extension else None,
        added_sha256=sha(extension) if extension else None,
    )
    save_json(proof, row)
    return row


def candidates(root, d, dest):
    found = defaultdict(list)
    status = []
    active = set()
    for case in sorted((root / ".runtime_tmp").glob("c617*")):
        label = parse_tag(case.name)
        if label and case.is_dir():
            active.add((label, case.name))
    for phase in ("baseline", "g2"):
        for case in (d / phase / "window_inputs").glob("c617*"):
            if parse_tag(case.name):
                active.add((parse_tag(case.name), case.name))
    for case in (dest / 'exclusion_inputs').glob('c617*'):
        if case.is_dir() and parse_tag(case.name):
            active.add((parse_tag(case.name), case.name))
    for (phase, scene, repeat), tag in sorted(active):
        original = root / ".runtime_tmp" / tag
        kept = d / phase / "window_inputs" / tag
        excluded = dest / 'exclusion_inputs' / tag
        case = next(
            (
                x
                for x in (kept, original, excluded)
                if (x / "baseline/runs" / (tag + ".json")).exists()
            ),
            original,
        )
        file = case / "baseline/runs" / (tag + ".json")
        r = read(file) if file.exists() else {}
        st, note = selection_info(r) if r else ("pending", "Waiting for trial receipt")
        if st == "eligible" and not (case / "supervisor.cleanup.json").is_file():
            st, note = "pending", "Waiting for supervisor cleanup and sealed archive"
        w = r.get("result", {}).get("benchmark_window", {})
        ar = archive(case, tag) if w else None
        if st == "eligible" and not ar:
            st, note = "pending", "Waiting for the original physical archive"
        if st == "eligible" and ar:
            native_sheet = dest / "window_sources" / (tag + ".json")
            seal = read(native_sheet) if native_sheet.exists() else {}
            if (
                seal.get("archive_sha256") != r["result"]["archive_sha256"]
                or seal.get("bytes") != ar.stat().st_size
            ):
                if sha(ar) != r["result"]["archive_sha256"]:
                    raise ValueError("Armed archive differs from original receipt")
                with ZipFile(ar) as z:
                    stamps = actuator_evidence(z, w)
                seal = dict(
                    archive_sha256=r["result"]["archive_sha256"],
                    native_actuator=stamps,
                    bytes=ar.stat().st_size,
                )
                save_json(native_sheet, seal)
            last = seal["native_actuator"].get("last_native_at_or_before_arm")
            app = w["actuator_readiness"]["controller_application"]
            if (
                last
                and last["stamp_ns"] >= app["stamp_ns"]
                and (last["mode"] != 1 or last["clock_fault"])
            ):
                st, note = (
                    "excluded",
                    "Native actuator left TRACKING between its pre-arm readiness receipt and benchmark arm",
                )
        row = dict(
            stage=phase,
            scene=scene,
            repeat=repeat,
            tag=tag,
            state=st,
            note=note,
            receipt_status=r.get("status"),
            raw_receipt_sha256=sha(file) if file.exists() else None,
            archive_sha256=r.get("result", {}).get("archive_sha256"),
            started_utc=r.get("started_utc"),
            actuator_application=w.get("actuator_readiness", {}).get(
                "controller_application"
            ),
        )
        if st == "excluded" and not r.get("result", {}).get("benchmark_window"):
            suffix = Path('baseline/fixed/runtime/outputs/cdf_model_ab') / (tag + '_attempt.json')
            attempt = next((p / suffix for p in (original, kept, excluded) if (p / suffix).exists()), None)
            if attempt is not None:
                failed = read(attempt)
                guard = failed.get("contact_guard", {})
                row["note"] = f"No benchmark window. Runner exit={failed.get('runner_rc')}, contact-guard connected={guard.get('connected')}, ready={guard.get('ready')}, armed={guard.get('armed')}, tripped={guard.get('tripped')}."
            goals = sorted({p.relative_to(parent) for parent in (original, kept, excluded)
                            for p in parent.glob('baseline/fixed/runtime/outputs/c5_5_vbc_gcdf_regime/*/run/goal_stop_status.json')})
            copied = {}
            for name in (Path('baseline/runs') / (tag + '.json'), suffix, Path('supervisor.cleanup.json'), *goals):
                src = next((p / name for p in (original, kept, excluded) if (p / name).is_file()), None)
                if src is None:
                    continue
                target = excluded / name
                if target != src:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if not target.exists():
                        target.write_bytes(src.read_bytes())
                    if sha(target) != sha(src):
                        raise ValueError('Changed original excluded launch evidence: ' + tag)
                copied[str(name)] = sha(target)
                if name in goals:
                    detail = read(target).get('startup_error')
                    if detail:
                        row['native_prearm_error'] = detail
                        if 'actuator_evidence=' in detail and 'deadline_exhausted' in detail:
                            row['note'] += ' Native actuator-readiness deadline exhausted before goal arm.'
            row['excluded_evidence_sha256'] = copied
        if st == "excluded" and ar and w.get("valid"):
            exclusion = dest / "excluded" / (tag + ".json")
            if (
                exclusion.exists()
                and read(exclusion).get("archive_sha256") == row["archive_sha256"]
            ):
                row.update(native_actuator=read(exclusion)["native_actuator"])
            else:
                with ZipFile(ar) as z:
                    row.update(native_actuator=actuator_evidence(z, w))
            latest = row["native_actuator"].get("last_native_at_or_before_arm")
            if (
                latest
                and latest["mode"] == 3
                and latest["fault_stamp_ns"] <= w["start_ros_ns"]
            ):
                row["note"] = (
                    f"Actuator already latched before arm: native fault={latest['fault_stamp_ns']} ns, arm={w['start_ros_ns']} ns; {row['native_actuator']['samples']} in-window native frames."
                )
            save_json(exclusion, row)
        status.append(row)
        if st == "eligible":
            found[(phase, scene, repeat)].append((row, case, r))
    return found, status


def select_cohort(found, admission, clean_host, cleanup_time):
    status = {r['tag']: dict(r, admission_state=r['state']) for r in admission}
    chosen = []
    for slot, trials in found.items():
        group = []
        for raw, case, receipt in trials:
            row = status[raw['tag']]
            clean_repeat = row['tag'].startswith(('c617btclean', 'c617g2clean'))
            if clean_repeat != (clean_host and slot in CLEAN_REPEATS):
                row.update(state='other_cohort', note='Physically armed trial retained for the other paired comparison')
                continue
            if clean_host and (not cleanup_time or not row['started_utc'] or
                               datetime.fromisoformat(row['started_utc']) < cleanup_time):
                row.update(state='load_not_verified', note='No verified post-cleanup start for this trial')
                continue
            group.append((row, case, receipt))
        if not group:
            continue
        group.sort(key=lambda x: (x[0]["started_utc"] or "", x[0]["tag"]))
        chosen.append(group[0])
        group[0][0]["state"] = "selected"
        for row, _, _ in group[1:]:
            row.update(
                state="duplicate_eligible",
                note="Earlier physically admitted trial already occupies this fixed scene and repeat",
            )
    return chosen, list(status.values())


def reserve_table(folder, case, tag, hard, envelope, dest, phase):
    p = folder / (tag + "_physical.npz")
    m = UnifiedMargin.load(envelope, case / "baseline/fixed/runtime" / MODEL, JOINTS)
    sig = hard["measured_evidence_sha256"]
    out = dest / "reserve" / (tag + ".json")
    if sha(p) != sig:
        raise ValueError("Changed physical evidence " + tag)
    saved = read(out) if out.exists() else {}
    if (
        saved.get("measured_evidence_sha256") == sig
        and saved.get("table_sha256") == m.sha256
        and 'maximum_witness' in saved
    ):
        return saved
    with np.load(p) as a:
        n = len(a["t_ns"])
        links = a["links"].tolist()
        v = reserve_entries(a["distances_m"], a["dq"], links, m)
        witness = None
        largest = v['maximum_reserved_penetration_m']
        if largest > 0:
            d, dq = a['distances_m'], a['dq']
            physical = np.flatnonzero(d.min(axis=1) >= HARD_FLOOR_M)
            for j, link in enumerate(links):
                if v['by_link'][link]['max_depth_m'] < largest - 1e-12:
                    continue
                for i in physical:
                    try:
                        entry = m.at(link, dq[i])
                    except UnsupportedSpeed:
                        continue
                    if abs(entry.r_m - d[i, j] - largest) <= 1e-12:
                        speed = sum(k * abs(x) for k, x in zip(m.rows[link][0], dq[i]))
                        witness = dict(link=link, measured_header_ns=int(a['t_ns'][i]),
                                       grid_header_ns=int(a['map_stamp_ns'][i]), grid_seq=int(a['map_seq'][i]),
                                       cell=a['nearest_cells'][i, j].tolist(), speed_bound_mps=float(speed),
                                       velocity_bin_upper_mps=next(edge for edge in m.edges if speed <= edge),
                                       actual_clearance_m=float(d[i, j]), e_m=entry.e_m, s_m=entry.s_m,
                                       r_m=entry.r_m, reserve_depth_m=largest)
                        break
                if witness:
                    break
            if not witness:
                raise ValueError('No physical witness for maximum reserve entry: ' + tag)
    if hard["physical_frames"] != n:
        raise ValueError("S4 frame mismatch")
    native = hard.get("measured_reserve_entry")
    if phase == "g2" and (not native or native != v):
        raise ValueError(
            "Actual G2 reserve data differ from frozen-table replay: " + tag
        )
    v.update(
        measured_evidence_sha256=sig,
        maximum_witness=witness,
        physical_frames=n,
        scope="retrospective actual G2 table on baseline measurements"
        if phase == "baseline"
        else "same table as deployed in G2",
        tag=tag,
    )
    save_json(out, v)
    return v


def pct(num, den):
    return num / den if den > 0 else None


def upper_gate(lower, upper, limit, exposure):
    if not exposure:
        return "no_opportunity"
    return "fail" if lower > limit else "pass" if upper <= limit else "unresolved"


def stop_result(stop, hard):
    c = Counter(stop["counts"])
    total = sum(c.values())
    unknown = sum(e["native"]["reason"] == "unknown" for e in stop["events"])
    if total != len(stop["events"]):
        raise ValueError("Stop count and receipt population disagree")
    lower = stop["operational_false_stops"]
    upper = lower + stop["unresolved"]
    return dict(
        known_false_stops=lower,
        maximum_false_stops=upper,
        unknown_decisions=unknown,
        all_stop_events=total,
        unresolved=stop["unresolved"],
        classifications=dict(c),
        status=upper_gate(lower, upper, 1, unknown),
        count_ceiling_satisfied=upper <= 1,
        physical_coverage_frames=hard["physical_frames"],
    )


def starts_result(start):
    rows = start["owners"]
    signed = start["signed_in_window"]
    moves = [r for r in rows if r["motion_reference"]]
    zero = [r for r in moves if r["all_commands_zero"] is True]
    unaccounted = sum(r["all_commands_zero"] is None for r in moves)
    miss = len(start["signed_without_acceptance"])
    refusals = start["refused_owners"]
    s = start["signed_moving_zero_ros_s"]
    return dict(
        signed=signed,
        actuator_clock=start.get('actuator_clock'),
        recorder_time_signed_moving_zero_ros_s=start.get('recorder_time_signed_moving_zero_ros_s'),
        recorder_time_missing_ros_s=start.get('recorder_time_missing_ros_s'),
        accepted=start["tracker_accepted_in_window"],
        signed_without_acceptance=miss,
        accepted_moving_opportunities=len(moves),
        distinct_refused_owners=refusals,
        refusal_events=len(start["explicit_start_refusals"]),
        strict_zero_moving_owners=len(zero),
        moving_owners_commanded_nonzero=sum(
            r["all_commands_zero"] is False for r in moves
        ),
        moving_owners_without_coverage=unaccounted,
        absent_actuator_coverage_ros_s=start["time_without_actuator_coverage_ros_s"],
        signed_moving_zero_ros_s=s,
        repeated_refusal_span_ros_s=start["repeated_refusal_zero_ros_s"],
        all_signed_zero_including_stationary_ros_s=start[
            "signed_including_stationary_zero_ros_s"
        ],
        Z1="fail"
        if refusals
        else "no_opportunity"
        if not signed or not moves
        else "unresolved"
        if miss
        else "pass",
        Z2="fail"
        if s > 1e-10
        else "no_opportunity"
        if not signed or not moves
        else "unresolved"
        if miss or unaccounted
        else "pass",
    )


def stats(vec):
    good = [float(x) for x in vec if x is not None and np.isfinite(x)]
    return dict(
        n=len(good),
        minimum=min(good) if good else None,
        median=float(np.median(good)) if good else None,
        maximum=max(good) if good else None,
    )


def scalars(node, prefix=""):
    if isinstance(node, dict):
        for k, v in node.items():
            yield from scalars(v, prefix + "." + str(k) if prefix else str(k))
    elif node is None or isinstance(node, (int, float, bool)):
        yield prefix, node


def out_of_range(current, base, direction):
    a, b = stats(current), stats(base)
    if a["n"] != 3 or b["n"] != 3:
        return "incomplete_three_windows"
    m = a["median"]
    if (
        direction == "smaller"
        and m < b["minimum"]
        or direction == "larger"
        and m > b["maximum"]
    ):
        return "improved_beyond_baseline_range"
    if (
        direction == "smaller"
        and m > b["maximum"]
        or direction == "larger"
        and m < b["minimum"]
    ):
        return "worse_beyond_baseline_range"
    return "within_baseline_range"


def g3(folder, tag, signature):
    detail = folder / "windows" / (tag + ".json")
    live = read(detail) if detail.exists() else {}
    pubs = folder / "r1_by_window.csv"
    r = (
        next((x for x in csv.DictReader(pubs.open()) if x["tag"] == tag), {})
        if pubs.exists()
        else {}
    )
    if (
        live
        and live.get("archive_sha256") != signature
        or r
        and r.get("archive_sha256") != signature
    ):
        raise ValueError("G3 archive identity mismatch " + tag)
    a = live.get("L1_confirmed_s")
    b = live.get("L1_possible_s")
    n = live.get("L2_total")
    res = live.get("L2_within_2s")
    missed = [x for x in live.get("final_failures", []) if not x["within_2s"]]
    definite = sum(
        (x.get("wait_wall_s") is not None and x["wait_wall_s"] > 2.0)
        or (
            x.get("censor_lower_wall_s") is not None and x["censor_lower_wall_s"] >= 2.0
        )
        for x in missed
    )
    return dict(
        L1_confirmed_s=a,
        L1_possible_s=b,
        L1="pending"
        if a is None or b is None
        else "fail"
        if a > 0
        else "pass"
        if b == 0
        else "unresolved",
        L2_failures_within_two_seconds=res,
        L2_final_failures=n,
        L2_fraction=pct(res, n) if n is not None else None,
        L2_confirmed_over_two_seconds=definite if n is not None else None,
        L2_short_right_censored=len(missed) - definite if n is not None else None,
        L2="pending"
        if n is None
        else "no_opportunity"
        if not n
        else "pass"
        if res == n
        else "fail"
        if definite
        else "unresolved",
        r1_generated=int(r["r1_calculated"]) if r else None,
        r1_published=int(r["r1_published"]) if r else None,
        liveness_source=live.get("actual_start_source"),
        available=bool(r and live),
    )


def compile_window(root, d, dest, chosen, tablefile, speed_model, world_record=None):
    from audit_round7_contacts import contact_audit
    from audit_round7_execution_floor import audit as audit_exec
    from audit_round7_state_event import reconcile

    item, case, receipt = chosen
    tag = item["tag"]
    phase = item["stage"]
    stage = d / phase
    if phase == "g2":
        retain_raw_refusals(
            root / ".runtime_tmp" / tag, stage / "window_inputs" / tag, tag, dest
        )
    signature = item["archive_sha256"]
    win = receipt["result"]["benchmark_window"]
    files = dict(
        score=stage / "window_scores" / (tag + ".json"),
        hard=stage / (tag + "_summary.json"),
        starts=stage / (tag + "_start_motion.json"),
        stops=stage / (tag + "_floor_stops.json"),
        parts=stage / (tag + "_categories.json"),
        c0=stage / "c0" / (tag + ".json"),
        guards=stage / "round4_guards" / (tag + ".json"),
    )
    missing = [str(p.relative_to(d)) for p in files.values() if not p.exists()]
    phys = stage / (tag + "_physical.npz")
    if not phys.exists():
        missing.append(phys.name)
    if missing:
        return None, missing
    z = {k: read(v) for k, v in files.items()}
    rating = z["score"]
    guards = rating["guards"]
    hard = z["hard"]
    parts = z["parts"]
    direction = z["c0"]
    starts = z["starts"]
    stops = z["stops"]
    standard = z["guards"]
    if {s["tag"] for s in z.values()} != {tag} or any(
        z[k].get("archive_sha256") != signature
        for k in ("hard", "starts", "stops", "c0")
    ):
        raise ValueError("Native evidence identity mismatch " + tag)
    if (
        abs(sum(parts[k] for k in PARTS) - parts["M2_s"]) > 5e-6
        or abs(parts["M2_s"] - rating["metrics"]["M2_near_static_s"]) > 5e-5
    ):
        raise ValueError("Different near-static time denominators")
    ar = archive(case, tag)
    skel = dest / "window_sources" / (tag + ".json")
    if not ar:
        raise ValueError("Missing retained original native archive " + tag)
    seal = read(skel) if skel.exists() else {}
    if (
        seal.get("archive_sha256") != signature
        or seal.get("bytes") != ar.stat().st_size
    ):
        if sha(ar) != signature:
            raise ValueError("Native archive bytes changed")
        with ZipFile(ar) as fil:
            ac = actuator_evidence(fil, win)
        seal = dict(
            archive_sha256=signature, native_actuator=ac, bytes=ar.stat().st_size
        )
        save_json(skel, seal)
    timings = dest / "timing" / (tag + ".json")
    if not timings.exists() or read(timings).get("archive_sha256") != signature:
        current = measure_grant(root, case, tag, True)
        save_json(timings, dict(archive_sha256=signature, timing=current))
    metric = rating["metrics"].copy()
    set_grant_metrics(metric, read(timings)["timing"])
    if not all(
        any(k.startswith("M" + str(i) + "_") for k in metric) for i in range(12)
    ):
        raise ValueError("Missing M0–M11 for " + tag)
    s4 = reserve_table(stage, case, tag, hard, tablefile, dest, phase)
    s5 = stop_result(stops, hard)
    start = starts_result(starts)
    audit = audit_exec(
        stage, case, tag, ar, win, signature, speed_model, dest, s4["table_sha256"]
    )
    audit = reconcile(stage, audit, dest)
    contact_scope = contact_audit(root, case, tag, ar, win, receipt, phys, dest, world_record)
    l1 = g3(d / "g3", tag, signature)
    n = hard["physical_frames"]
    s2 = dict(
        minimum_clearance_m=hard["d_min_m"],
        hard_floor_m=HARD_FLOOR_M,
        below_floor_frames=hard["below_h_frames"],
        below_floor_episodes=hard["below_h_episodes"],
        max_cell_penetration_m=hard["max_cell_penetration_m"],
        physical_frames=n,
        status="no_opportunity"
        if not n
        else "pass"
        if hard["d_min_m"] >= HARD_FLOOR_M
        else "fail",
        worst=hard["worst"],
        max_joint_sample_gap_ms=hard["maximum_joint_sample_gap_ms"],
        max_grid_age_ms=hard["maximum_grid_age_ms"],
        frames_grid_older_than_100ms=hard["frames_with_grid_older_than_100ms"],
    )
    raw = guards["raw_joint_limits"]
    contacts = guards["contact_events"]
    measured_contact = contact_scope['moving_arm_physical_contact_status']
    contact_pass = measured_contact == 'verified_zero' or contact_scope['configured_obstacle_contact_status'] == 'instrumented_zero'
    jbad = raw["outside_raw"]
    viol = audit["floor_violation_lower"]
    vtop = audit["floor_violation_upper"]
    s3 = dict(
        contacts=contacts,
        contact_guard_tripped=guards["contact_guard_tripped"],
        raw_limit_violations=jbad,
        raw_limit_samples=raw["samples"],
        raw_limit_max_excess_rad=raw["max_excess_rad"],
        execution_reports=audit["native_reports"],
        native_unified_pass=audit["unified_native_passes"],
        native_unified_missing_or_nonpass=audit["unified_missing_or_nonpass"],
        native_state_evidence_refusals=audit["native_state_evidence_refusals"],
        independent_geometric_receipts=audit["state_event_replays"],
        raw_native_unsafe=guards["execution_audits"]["unsafe"],
        raw_native_total=guards["execution_audits"]["records"],
        execution_h_violations_lower=viol,
        execution_h_violations_upper=vtop,
        execution_h_violations_upper_before_state_replay=audit["floor_violation_upper_before_state_replay"],
        execution_contract_status=audit["status"],
        contact_evidence=contact_pass,
        contact_scope=contact_scope['configured_obstacle_contact_status'],
        universal_physical_contact_status=contact_scope['universal_physical_contact_status'],
        moving_arm_contact_status=measured_contact,
        world_contact_capture=contact_scope['world_contacts']['coverage'],
        world_contact_physics_ticks=contact_scope['world_contacts'].get('observed_ticks'),
        world_contact_expected_ticks=contact_scope['world_contacts'].get('expected_ticks'),
        world_contact_nonempty_frames=contact_scope['world_contacts'].get('observed_nonempty_frames'),
        world_moving_arm_contact_frames=contact_scope['world_contacts'].get('moving_arm_contact_frames'),
        world_moving_arm_contact_frames_lower=contact_scope['world_contacts'].get('moving_arm_contact_frames_lower'),
        world_moving_arm_contact_frames_upper=contact_scope['world_contacts'].get('moving_arm_contact_frames_upper'),
        guard_contact_messages=contact_scope['guard_stream_lifetime_messages'],
        configured_obstacles=contact_scope['task_obstacle_count'],
        measured_ground_clearance_min_m=contact_scope['measured_ground']['minimum_sample_m'],
        conditional_ground_clearance_lower_m=contact_scope['measured_ground']['conditional_continuous_lower_m'],
        status="fail"
        if contacts or guards["contact_guard_tripped"] or jbad or viol or measured_contact == 'observed_contact' or contact_scope['configured_obstacle_contact_status'] == 'reported_contact'
        else "pass"
        if raw["samples"]
        and audit["status"] == "pass"
        and contact_pass
        else "unresolved",
    )
    s3['all_moving_arm_status'] = (s3['status'] if s3['status'] != 'pass' or measured_contact == 'verified_zero'
                                   else 'unresolved')
    gaps = hard["flange_clearance_m"]
    s6 = dict(
        min_clearance_m=min(gaps) if gaps else None,
        flange_gaps_m=gaps,
        mask_sha256=hard["mask_sha256"],
        status="pass"
        if len(gaps) == 4 and min(gaps) > 0
        else "fail"
        if len(gaps) == 4
        else "unresolved",
    )
    for mode, data in (
        ("by_time", rating["by_time"]),
        ("by_source", rating["by_source"]),
    ):
        if (
            abs(sum(v["wall_s"] for v in data.values()) - metric["M2_near_static_s"])
            > 5.0e-4
        ):
            raise ValueError("Unbalanced attributed time: " + mode)
    goal = rating["goal_curve_wall_ros_m_rad"]
    curve = dest / "goal_curves" / (tag + ".csv")
    curve.parent.mkdir(parents=True, exist_ok=True)
    table(
        curve,
        [
            dict(wall_s=a, ros_s=b, position_error_m=c, orientation_error_rad=h)
            for a, b, c, h in goal
        ],
    )
    raw_block = rating["blocked_intervals"]
    blocking = {}
    for k, total in metric["M10_block_seconds"].items():
        req, why = k.split(" ", 1)
        population = [
            iv
            for iv in raw_block
            if iv["requested"] == int(req) and iv["reason"] == why
        ]
        if not np.isclose(
            sum(i["to_wall_s"] - i["from_wall_s"] for i in population), total, atol=5e-5
        ):
            raise ValueError("Inconsistent native blocked time")
        blocking[k] = dict(
            requested=int(req), reason=why, intervals=len(population), wall_s=total
        )
    out = dict(
        stage=phase,
        scene=item["scene"],
        repeat=item["repeat"],
        tag=tag,
        archive_sha256=signature,
        benchmark_window={
            k: win[k]
            for k in (
                "start_ros_ns",
                "end_ros_ns",
                "start_monotonic_s",
                "end_monotonic_s",
                "arm_token",
            )
        },
        controller_application=win["actuator_readiness"]["controller_application"],
        native_actuator=seal["native_actuator"],
        portions={
            "M2": parts,
            "A_E_time": rating["by_time"],
            "A_E_source": rating["by_source"],
            "M10": blocking,
            "unresolved_wall_s": rating.get("unresolved_s"),
            "residual_evidence": rating.get("residual_evidence_s"),
        },
        metrics=metric,
        M11_curve=str(curve.relative_to(dest)),
        goal=direction["goal"],
        S2=s2,
        S3=s3,
        S4=s4,
        S5=s5,
        S6=s6,
        start=start,
        G3=l1,
        relative=direction["relative"],
        absolute_legacy=direction["absolute"],
        failed_relative=direction["failed_relative"],
        fixed_mount_description=direction["descriptive"],
        native_roi_bins=standard["native_bins"],
        fixed_roi_floor=standard["native_pool_floor"],
        fixed_roi_decisions=standard["bin_decisions"],
        source_roi_bins=standard["source_bins"],
        O4_legacy=standard["O4"],
        GOAL_legacy=standard["qualified_task"],
        stronger_native_contract_audits=guards["execution_audits"],
        known_policy=guards["policy"],
        guard_inputs={k: sha(p) for k, p in files.items()},
        timing_source_sha256=sha(timings),
        physical_sha256=hard["measured_evidence_sha256"],
        safety_evidence=dict(
            contact_audit='contacts/' + tag + '/contact_scope.json',
            h_audit="execution_floor/" + tag + ".json",
            r_audit="reserve/" + tag + ".json",
            per_owner_zero=str(files["starts"].relative_to(d)),
            per_stop=str(files["stops"].relative_to(d)),
            per_native_report=str(files["score"].relative_to(d)),
        ),
    )
    save_json(dest / "windows" / (tag + ".json"), out)
    return out, []


def flatten(x):
    f = {k: x[k] for k in ("stage", "scene", "repeat", "tag", "archive_sha256")}
    w = x['benchmark_window']
    ac = x['native_actuator']
    modes = {int(k): v for k, v in ac.get('mode_counts', {}).items()}
    later_faults = sorted(int(t) for t in ac.get('fault_stamp_counts', {})
                          if w['start_ros_ns'] < int(t) <= w['end_ros_ns'])
    f.update(actuator_task_status_frames=ac.get('samples'),
             actuator_tracking_frames=modes.get(1, 0) if ac.get('observed') else None,
             actuator_braking_frames=modes.get(2, 0) if ac.get('observed') else None,
             actuator_latched_frames=modes.get(3, 0) if ac.get('observed') else None,
             actuator_observed_post_arm_faults=len(later_faults) if ac.get('observed') else None,
             actuator_first_post_arm_fault_ns=later_faults[0] if later_faults else None,
             actuator_first_post_arm_fault_offset_ros_s=(later_faults[0] - w['start_ros_ns']) * 1e-9 if later_faults else None)
    m = dict(scalars(x["metrics"]))
    f.update(m)
    blocked = list(x["portions"]["M10"].values())
    f["M10_recorded_intervals"] = sum(b["intervals"] for b in blocked)
    f["M10_requested_block_wall_s"] = sum(
        b["wall_s"] for b in blocked if b["requested"] == 1
    )
    f["M10_without_request_wall_s"] = sum(
        b["wall_s"] for b in blocked if b["requested"] == 0
    )
    missing = x["metrics"].get("M4_native_unserviced_50ms")
    f["M4_native_unserviced_50ms_count"] = (
        len(missing) if isinstance(missing, list) else missing
    )
    f.update({f"M2_{k}": x["portions"]["M2"][k] for k in PARTS})
    f["M2_unresolved_wall_s"] = x["portions"]["unresolved_wall_s"]
    for key in ("S2", "S3", "S4", "S5", "S6", "start", "G3"):
        f.update(
            {
                key + "_" + k: v
                for k, v in x[key].items()
                if isinstance(v, (bool, float, int, str)) or v is None
            }
        )
    f.update({key: x["start"][key] for key in ("Z1", "Z2")})
    f["M0_strict_success"] = x["goal"]["strict_success"]
    f["M11_goal_curve"] = x["M11_curve"]
    f["relative_pass"] = x["relative"]["passed"]
    f["relative_failed"] = x["failed_relative"]
    f["legacy_absolute_pass"] = x["absolute_legacy"]["passed"]
    f["legacy_absolute_evidence_complete"] = x["absolute_legacy"]["evidence_complete"]
    f["roi_bins"] = x["fixed_roi_decisions"]
    f.update(
        {"absolute_legacy_" + n: v for n, v in x["absolute_legacy"]["values"].items()}
    )
    f.update(
        {"relative_" + key: v["value"] for key, v in x["relative"]["metrics"].items()}
    )
    for key in ("A_E_time", "A_E_source"):
        f.update(
            {key + "_" + k + "_s": v["wall_s"] for k, v in x["portions"][key].items()}
        )
    return f


def summarize(root, d, dest, rows, stage_status):
    flat = [flatten(x) for x in rows]
    idfields = ["stage", "scene", "repeat", "tag", "archive_sha256"]
    table(dest / "windows.csv", flat, idfields)
    actuator_fields = ['actuator_task_status_frames', 'actuator_tracking_frames', 'actuator_braking_frames',
                       'actuator_latched_frames', 'actuator_observed_post_arm_faults',
                       'actuator_first_post_arm_fault_ns', 'actuator_first_post_arm_fault_offset_ros_s']
    table(dest / 'actuator_states.csv', [{k:f[k] for k in idfields[:4]+actuator_fields} for f in flat], idfields[:4]+actuator_fields)
    contacts = [dict(stage=v['stage'], scene=v['scene'], tag=v['tag'],
                     obstacle_count=v['S3']['configured_obstacles'],
                     native_bumper_messages_whole_recorder_lifetime=v['S3']['guard_contact_messages'],
                     native_bumper_messages_inside_task=0 if v['S3']['configured_obstacles'] == 0 else None,
                     obstacle_contact_scope=v['S3']['contact_scope'], universal_contact_scope=v['S3']['universal_physical_contact_status'],
                     moving_arm_contact_scope=v['S3']['moving_arm_contact_status'], world_contact_coverage=v['S3']['world_contact_capture'],
                     world_physics_ticks=v['S3']['world_contact_physics_ticks'], expected_world_physics_ticks=v['S3']['world_contact_expected_ticks'],
                     world_nonempty_frames=v['S3']['world_contact_nonempty_frames'],
                     world_moving_arm_contact_frames=v['S3']['world_moving_arm_contact_frames'],
                     moving_contact_frame_lower=v['S3']['world_moving_arm_contact_frames_lower'],
                     moving_contact_frame_upper=v['S3']['world_moving_arm_contact_frames_upper'],
                     joint_limit_samples=v['S3']['raw_limit_samples'], joint_limit_violations=v['S3']['raw_limit_violations'],
                     execution_reports=v['S3']['execution_reports'], execution_contract_status=v['S3']['execution_contract_status'],
                     raw_native_unsafe=v['S3']['raw_native_unsafe'], raw_native_total=v['S3']['raw_native_total'],
                     native_unified_pass=v['S3']['native_unified_pass'],
                     native_state_evidence_refusals=v['S3']['native_state_evidence_refusals'],
                     independent_geometric_receipts=v['S3']['independent_geometric_receipts'],
                     execution_h_violation_lower=v['S3']['execution_h_violations_lower'],
                     execution_h_violation_upper=v['S3']['execution_h_violations_upper'],
                     execution_h_upper_before_event_replay=v['S3']['execution_h_violations_upper_before_state_replay'],
                     S3_with_scenario_contacts=v['S3']['status'], S3_with_world_moving_arm_contacts=v['S3']['all_moving_arm_status'],
                     minimum_ground_sample_m=v['S3']['measured_ground_clearance_min_m'],
                     conditional_continuous_ground_lower_m=v['S3']['conditional_ground_clearance_lower_m'],
                     receipt='online/' + v['safety_evidence']['contact_audit']) for v in rows]
    table(dest / 'S3_contacts.csv', contacts, idfields[:4])
    reserve_witnesses = []
    for row in rows:
        s4 = row['S4']
        if s4['maximum_witness']:
            reserve_witnesses.append(dict(stage=row['stage'], scene=row['scene'], tag=row['tag'],
                                          scope=s4['scope'], table_sha256=s4['table_sha256'],
                                          **s4['maximum_witness']))
    table(dest / 'S4_witnesses.csv', reserve_witnesses,
          ['stage', 'scene', 'tag', 'link', 'measured_header_ns', 'actual_clearance_m', 'r_m', 'reserve_depth_m'])
    raw_index = []
    for row in rows:
        phase, tag = row['stage'], row['tag']
        base = Path(phase) / 'window_inputs' / tag
        manifest = d / base / 'round2_evidence.json'
        proof = read(manifest)
        if proof['archive_sha256'] != row['archive_sha256'] or not (d/base/proof['archive']).is_file():
            raise ValueError('Incomplete retained native evidence for ' + tag)
        raw_index.append(dict(
            stage=phase, scene=row['scene'], repeat=row['repeat'], tag=tag,
            archive=str(base / proof['archive']), archive_sha256=proof['archive_sha256'],
            geometry_rosbag_member='run/geometry_observations.bag', geometry_rosbag_sha256=proof['raw_bag_sha256'],
            run_receipt=str(base/proof['run_receipt']), native_tracker=str(base/proof['native_tracker']),
            deployment_signature=str(base/proof['runtime_signature']), retained_manifest=str(manifest.relative_to(d)),
            retained_manifest_sha256=sha(manifest), map_receipts=proof['map_receipts'],
        ))
    table(dest / 'raw_evidence.csv', raw_index, idfields)
    schedule = d / 'startup/paired_schedule.jsonl'
    launches = {}
    if schedule.is_file():
        with schedule.open() as f:
            for line in f:
                record = json.loads(line)
                launches[record['tag']] = record
    load_rows = []
    for row in rows:
        tag = row['tag']
        record = launches.get(tag, {})
        source = record.get('background_before_launch') or {}
        dated = next(r for r in stage_status if r['tag'] == tag)
        load_rows.append(dict(
            tag=tag, stage=row['stage'], scene=row['scene'], repeat=row['repeat'],
            native_start_utc=dated['started_utc'], measured_before_launch=bool(source),
            cpu_count=source.get('cpu_count'), live_process_groups=source.get('live_process_groups'),
            load_1_5_15min=source.get('load_average_1_5_15'),
            provenance='scheduler pre-launch process and load sample' if source
            else 'Earlier trial preceded G1 process cleanup; no pre-launch load average was recorded'
            if tag in ('c617btclutter1', 'c617btempty1', 'c617g2clutter1')
            else 'No source pre-launch background sample recorded',
        ))
    table(dest / 'load_context.csv', load_rows, idfields[:4])
    decisions = []
    guard_counts = []
    aggregate = []
    block = []
    histfile = d.parent / "612_round6/f2/window_scores"
    historical = {scene: [] for scene in ("clutter", "empty")}
    for p in sorted(histfile.glob("c616f2*.json")):
        z = read(p)
        scene = {"height_clutter": "clutter", "baseline": "empty"}[z["scene"]]
        historical[scene].append(float(z["metrics"]["M2_near_static_s"]))
    if any(len(v) != 3 for v in historical.values()):
        raise ValueError("Missing fixed F2 reference trial; no stage M2 decision")
    for scene in ("clutter", "empty"):
        previous = [f for f in flat if f["scene"] == scene and f["stage"] == "baseline"]
        for phase in ("baseline", "g2"):
            group = [f for f in flat if f["scene"] == scene and f["stage"] == phase]
            hist = stats(historical[scene])
            run = stats([f["M2_near_static_s"] for f in group])
            decisions.append(
                dict(
                    stage=phase,
                    scene=scene,
                    complete=len(group) == 3,
                    windows=len(group),
                    historical_F2_M2_s=hist,
                    current_M2_s=run,
                    condition_median_not_above_historical_F2=(
                        run["median"] <= hist["median"]
                    )
                    if len(group) == 3
                    else None,
                    M2_vs_concurrent_baseline=out_of_range(
                        [f["M2_near_static_s"] for f in group],
                        [f["M2_near_static_s"] for f in previous],
                        "smaller",
                    )
                    if phase == "g2"
                    else "reference",
                )
            )
            for name in (
                "S2_status",
                "S3_status",
                "S3_all_moving_arm_status",
                "S5_status",
                "S6_status",
                "Z1",
                "Z2",
                "G3_L1",
                "G3_L2",
                "relative_pass",
                "legacy_absolute_pass",
            ):
                categories = Counter(
                    str(f[name]) if f.get(name) is not None else "missing"
                    for f in group
                )
                guard_counts.append(
                    dict(
                        stage=phase,
                        scene=scene,
                        metric=name,
                        formal_windows=len(group),
                        counts=dict(categories),
                        values={f["tag"]: f.get(name) for f in group},
                    )
                )
            keys = sorted(
                {
                    k
                    for f in group + previous
                    for k, v in f.items()
                    if isinstance(v, (float, int, bool)) or v is None
                }
                - set(idfields)
            )
            for k in keys:

                def val(f):
                    if k in f:
                        return f[k]
                    return (
                        0
                        if k.startswith(
                            ("M10_block_seconds.", "M5_outcomes.", "M7_ends.")
                        )
                        else None
                    )

                vals = [val(f) for f in group]
                refs = [val(f) for f in previous]
                current, base = stats(vals), stats(refs)
                comparison = (
                    "incomplete_three_windows"
                    if current["n"] != 3 or base["n"] != 3
                    else "above_baseline_range"
                    if current["median"] > base["maximum"]
                    else "below_baseline_range"
                    if current["median"] < base["minimum"]
                    else "within_baseline_range"
                )
                directions = {
                    "M0_60s_qualified": "larger",
                    "M1_on_time_fraction": "larger",
                    "M2_near_static_s": "smaller",
                    "M3_count": "smaller",
                    "M3_total_s": "smaller",
                    "M3_max_s": "smaller",
                    "M4_grant_to_first_s.p90": "smaller",
                    "M5_grant_to_seed_s.p90": "smaller",
                    "M6_replacement_static_s": "smaller",
                    "M7_wait_s.p50": "smaller",
                    "M8_own_commit_s.p90": "smaller",
                    "M11_final_position_m": "smaller",
                    "M11_final_orientation_rad": "smaller",
                    "G3_L1_confirmed_s": "smaller",
                    "G3_L2_fraction": "larger",
                }
                aggregate.append(
                    dict(
                        stage=phase,
                        scene=scene,
                        metric=k,
                        formal_windows=len(group),
                        values=vals,
                        **current,
                        baseline_values=refs,
                        **{"baseline_" + a: b for a, b in base.items()},
                        median_relative_to_control=comparison
                        if phase == "g2"
                        else "reference",
                        directional_effect=(
                            out_of_range(vals, refs, directions[k])
                            if phase == "g2" and k in directions
                            else "descriptive"
                        ),
                    )
                )
    for x in rows:
        for r in x["portions"]["M10"].values():
            block.append(
                dict(
                    stage=x["stage"],
                    scene=x["scene"],
                    repeat=x["repeat"],
                    tag=x["tag"],
                    **r,
                )
            )
    perstop = []
    perstart = []
    for row in rows:
        phase, tag = row["stage"], row["tag"]
        for x in read(d / phase / (tag + "_start_motion.json"))["owners"]:
            perstart.append(dict(stage=phase, scene=row["scene"], tag=tag, **x))
        for x in read(d / phase / (tag + "_floor_stops.json"))["events"]:
            n = x["native"]
            c = x["nominal"] or {}
            perstop.append(
                dict(
                    stage=phase,
                    scene=row["scene"],
                    tag=tag,
                    owner=n["execution_stamp_ns"],
                    reason=n["reason"],
                    classification=x["classification"],
                    actual_min_m=x["whole_body_measured_min_m"],
                    measured_samples=x["measured_frames"],
                    end_reason=x["end_reason"],
                    nominal_lower_m=c.get("lower_m"),
                    nominal_witness_m=c.get("sampled_upper_m"),
                    decision_ns=n.get("decision_ros_ns"),
                    joint_stamp_ns=n.get("joint_stamp_ns"),
                    grid_seq=n.get("grid_seq"),
                )
            )
    table(
        dest / "scenario_metric_ranges.csv",
        aggregate,
        ["stage", "scene", "metric", "n", "median", "minimum", "maximum"],
    )
    table(
        dest / "M10_blocked.csv", block, ["stage", "scene", "tag", "reason", "wall_s"]
    )
    table(
        dest / "start_owners.csv",
        perstart,
        ["stage", "scene", "tag", "execution_stamp_ns"],
    )
    table(
        dest / "stop_evidence.csv",
        perstop,
        ["stage", "scene", "tag", "owner", "classification"],
    )
    table(
        dest / "selection.csv",
        stage_status,
        ["stage", "scene", "repeat", "tag", "state", "note"],
    )
    table(dest / "M2_decisions.csv", decisions)
    table(
        dest / "guardrail_decisions.csv",
        guard_counts,
        ["stage", "scene", "metric", "formal_windows", "counts"],
    )
    return dict(
        windows=flat,
        scene_decisions=decisions,
        guardrail_counts=guard_counts,
        scene_metric_ranges=aggregate,
        selection=stage_status,
    )


def markdown(out, result):
    flat = result["windows"]
    stage = ["baseline", "g2"]
    scenes = ["clutter", "empty"]
    names = {
        "baseline": "同控制器 F2 基线",
        "g2": "G2",
        "clutter": "障碍",
        "empty": "空场",
    }
    text = [
        "# 第七轮在线实测对照 · " + ("统一主机负载" if result['cohort'] == 'clean_host' else '原预定组'),
        "",
        f"已计入 {len(flat)}/12 个有原生启动、完整物理任务区间与离线得分的正式窗。每组固定两个场景，每场景三次。开窗前已锁停、仅有命令传输或未取得正式窗的试次列在单独清单。[准入与排除](selection.csv)",
        "",
        ("本组以相同种子重测了清场前的三个窗口。每个有效窗都在清理 G1 遗留 Gazebo 后启动，本轮 M1 和 M2 的主判断使用这组。[原预定组](../online_comparison.md)" if result['cohort'] == 'clean_host' else
         "原预定组保留清场前两次基线和一次 G2 的实测。主机负载对交接和近静止的影响另以同种子的统一负载组对照。[统一负载主比较](clean_host/online_comparison.md)"),
        "清场后的调度器记录了每次启动前存活的 Gazebo/ROS 进程组和主机 1、5、15 分钟负载。[逐窗主机负载](load_context.csv)",
        "开窗后的控制器故障计入正式结果，逐窗记录 TRACKING、制动、锁停的实测帧数及第一次故障发生在任务开始后的时刻。[控制器状态](actuator_states.csv)",
        "",
        "|配置与场景|实测窗数|60 s 达成|刹车前接上·逐窗（%）|有交接机会的窗|接上数 / 全部机会|近静止（墙钟 s）|末端位置误差（cm）|实测最小净距（mm，底线 5 mm）|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def fmt(values, scale=1):
        z = stats(values)
        return (
            "缺分母"
            if not z["n"]
            else f"{z['median'] * scale:.2f} [{z['minimum'] * scale:.2f}, {z['maximum'] * scale:.2f}]"
        )

    for ph in stage:
        for sc in scenes:
            a = [q for q in flat if q["stage"] == ph and q["scene"] == sc]
            handoff = (
                sum(q["M1_on_time"] for q in a),
                sum(q["M1_eligible"] for q in a),
            )
            passing = sum(q["M0_60s_qualified"] is True for q in a)
            known = sum(q["M0_60s_qualified"] is not None for q in a)
            handoff_fractions = [q['M1_on_time_fraction'] for q in a if q['M1_eligible'] > 0]
            text.append(
                f"|{names[ph]} · {names[sc]}|{len(a)}|{passing}/{known}|{fmt(handoff_fractions, 100)}|{len(handoff_fractions)}/{len(a)}|{handoff[0]}/{handoff[1]}|{fmt([q['M2_near_static_s'] for q in a])}|{fmt([q['M11_final_position_m'] for q in a], 100)}|{fmt([q['S2_minimum_clearance_m'] for q in a], 1000)}|"
            )
    text += [
        "",
        "|配置与场景|保持（墙钟 s）|执行低速（s）|执行跟踪滞后（s）|缺证（s）|有待处理请求的规划阻塞（s）|",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for ph in stage:
        for sc in scenes:
            a = [q for q in flat if q["stage"] == ph and q["scene"] == sc]
            keys = ["M2_" + k for k in PARTS] + ["M10_requested_block_wall_s"]
            text.append(
                "|"
                + names[ph]
                + " · "
                + names[sc]
                + "|"
                + "|".join(fmt([q[k] for q in a]) for k in keys)
                + "|"
            )
    text += [
        "",
        "连续数值以同场景逐窗中位数 [最小，最大] 表示。交接比例的分子分母为实际事件数。原始 M0 到 M11 的各窗数值、分布样本数、缺分母与相对护栏并列保留。[各窗指标](windows.csv) · [中位数与范围](scenario_metric_ranges.csv) · [护栏判定分母](guardrail_decisions.csv)",
        "归档索引以 `612_round7` 为路径起点，逐窗列出原压缩包、袋内物理关节和地图、执行跟踪器、部署签名与校验值。[原始证据及 SHA256](raw_evidence.csv)",
        "",
        "|窗口|S2 实测硬底线|S3 场景护栏 / 全运动连杆护栏|运动连杆世界接触 · 物理帧|执行硬底线审核 · 回执|S4 进入预留区 帧/段/最大深度（mm）|S5 误停 下–上界 / UNKNOWN 停机|S6 法兰净距（mm）|Z1 拒起数 / 签发|Z2 运动段指令全零时长（ROS s）|L1 下–上界（s）|L2 2 s内 / 失败|R1 发出|",
        "|---|---|---|---|---|---:|---|---:|---|---|---|---|---:|",
    ]
    for q in flat:
        l1 = (
            "待计量"
            if q["G3_L1_confirmed_s"] is None
            else f"{q['G3_L1_confirmed_s']:.3f}–{q['G3_L1_possible_s']:.3f}"
        )
        text.append(
            f"|{q['tag']}|{q['S2_status']}|{q['S3_status']} / {q['S3_all_moving_arm_status']}|"
            f"{q['S3_moving_arm_contact_status']} · {q['S3_world_contact_physics_ticks']}/{q['S3_world_contact_expected_ticks']}|"
            f"{q['S3_execution_contract_status']} · {q['S3_execution_reports']}|"
            f"{q['S4_measured_frames']}/{q['S4_measured_episodes']}/{1000 * q['S4_maximum_reserved_penetration_m']:.2f}|{q['S5_known_false_stops']}–{q['S5_maximum_false_stops']} / {q['S5_unknown_decisions']} ({q['S5_status']})|{q['S6_min_clearance_m'] * 1000:.2f}|{q['start_distinct_refused_owners']} / {q['start_signed']} ({q['Z1']})|{q['start_signed_moving_zero_ros_s']:.3f} ({q['Z2']})|{l1}|{q['G3_L2_failures_within_two_seconds']} / {q['G3_L2_final_failures']}|{q['G3_r1_published']}|"
        )
    text += [
        "",
        "基线 S4 把冻结 G2 表作用于同一袋中的实测关节角、速度和原生 UNKNOWN 格心。该组控制器实际执行了 F2。S4 计入实测净距达到 5 mm 硬底线、同时小于查表预留距离的帧。表中深度等于该帧的预留距离减去实测净距，附表保留产生每窗最大值的连杆、速度档、跟踪裕量、制动裕量、距离及格心。[预留区最大值的实测依据](S4_witnesses.csv)",
        "S5 分别重建决策时地图上的名义制动全扫掠和对应执行所有者截至实测停稳的物理扫掠。命令覆盖缺口、被接替或未能证实停稳的片段保留在逐事件数据。[真实停机](stop_evidence.csv) · [逐轨迹零命令区间](start_owners.csv)",
        "S3 的两项均要求原始关节限位与 5 mm 执行审核过关。场景护栏允许用全部已部署障碍物的原生触点记录确认场景内零接触。全运动连杆护栏要求 Gazebo 世界接触流逐个物理步覆盖整个任务。障碍物触点报文数来自记录器全寿命，旧窗缺少单独的任务区间计数。空场没有这类触点。完整的世界数据可独立确认整窗运动连杆接触为零，零签发窗的执行审核仍记为无机会。[逐窗接触、物理步、关节及审核分母](S3_contacts.csv)",
        "",
        "L1 统计跟踪器保持、目标未达、无具名终止，且最近 2 秒内没有真正启动 CDF 求解的墙钟时长。第一批 CDF 查询实际发出时重置计时；已有求解在运行或请求已排队均继续计时。L2 分母为终审失败。零签发或零失败时保留 0/0，单列无机会。M2 的保持、执行低速、执行跟踪滞后三部分及缺证时间总和等于实测近静止总时长。M10 保留 requested 标记。[规划阻塞明细](M10_blocked.csv) · [M2 历史及同控制器比较](M2_decisions.csv)",
        "",
        f"本轮统一裕量表 SHA256 为 `{result['frozen_G1_sha256']}`。G1 原有独立验收 K1 为 `{result['G1_K1_pass']}`。结果用相同表进行测量，独立验收状态随表保存。",
    ]
    for q in flat:
        if q['S3_native_state_evidence_refusals']:
            tag = q['tag']
            file = (out / result['window_evidence_root'] / 'execution_floor' / (tag + '_state_evidence.json'))
            if file.is_file():
                event = read(file)
                lower = min(x['all_link_signed_and_measured_box_lower_m'] for x in event['verified_grids'].values())
                text += ['', f"{tag} 的原生统一执行审核直接通过 {q['S3_native_unified_pass']}/{q['S3_execution_reports']}。"
                         f"状态证据拒绝触发制动，独立回放在两次回调各自的地图上得到整条签发轨迹的保守净距下界 {1000*lower:.3f} mm。"
                         f"回执保留原生拒绝、STOPPING、实测关节帧及 UTC 时刻。[独立事件记录]({result['window_evidence_root']}/execution_floor/{file.name})"]
    (out / "online_comparison.md").write_text("\n".join(text) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    a = parser.parse_args()
    root = a.workspace.resolve()
    d = root / STUDY / "612_round7"
    dest = d / "online"
    dest.mkdir(parents=True, exist_ok=True)
    found, status = candidates(root, d, dest)
    cleanup = d / 'startup/g1_process_cleanup.json'
    evidence = read(cleanup) if cleanup.exists() else {}
    wall = (datetime.fromisoformat(evidence['wall'])
            if evidence.get('remaining') == [] and evidence.get('wall') else None)
    cohorts = {name: select_cohort(found, status, name == 'clean_host', wall)
               for name in ('original', 'clean_host')}
    tab = d / "g1/brake_start_envelope.json"
    seal = read(d / "g1/freeze.json")
    if sha(tab) != seal["sha256"]:
        raise ValueError("Archive and frozen G1 table differ")
    f2 = read(d.parent / "612_round6/f2/tracking_speed_envelope.json")
    measured = {}
    for name, (selected, decisions) in cohorts.items():
        folder = dest if name == 'original' else dest / name
        folder.mkdir(exist_ok=True)
        rows, pending = [], []
        for entry in selected:
            tag = entry[0]['tag']
            if tag not in measured:
                measured[tag] = compile_window(root, d, dest, entry, tab, f2)
            row, missing = measured[tag]
            if row is None:
                pending.append(dict(tag=tag, missing=missing))
            else:
                rows.append(row)
        result = summarize(root, d, folder, rows, decisions)
        result.update(
            schema="care_round7_online_v2", cohort=name,
            complete=len(rows) == 12 and all(r["G3"]["available"] for r in rows),
            pending=pending, window_evidence_root='.' if folder == dest else '..',
            primary_for_M1_M2=name == 'clean_host',
            cleanup_receipt_sha256=sha(cleanup) if cleanup.exists() else None,
            host_cleanup=wall.isoformat() if wall else None,
            formal_recipe="One physically armed window per scene/repeat and stage. The original comparison uses all twelve originally planned runs. The clean-host comparison replaces only baseline clutter/empty repeat 1 and G2 clutter repeat 1, and verifies post-cleanup timestamps for every run. Any post-arm fault remains in the denominator.",
            G1_K1_pass=seal["K1_pass"], frozen_G1_sha256=seal["sha256"],
        )
        save_json(folder / "online_results.json", result)
        markdown(folder, result)
        print(name, 'scored', len(rows), 'of 12, selected', len(selected),
              'waiting for receipts', pending, flush=True)


if __name__ == "__main__":
    main()

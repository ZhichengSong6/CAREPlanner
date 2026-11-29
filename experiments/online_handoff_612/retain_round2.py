"""Retain the signed case014 archives and source evidence for a portable offline replay."""

import argparse
import errno
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
from zipfile import ZipFile

from publish_study import keep_inputs
from score_window import extract


STUDY = Path("outputs/r1_unknown_task_lookahead_20261117")
RUNTIME = Path("baseline/fixed/runtime")
CASES = RUNTIME / "outputs/cdf_model_ab"
NODES = (
    "_trajectory_vbc_selector_node",
    "_execution_vbc_audit_trajectory_vbc_selector_node",
)
GEOMETRY = (
    "src/arm_description/urdf/Arm_with_self_filter_collision.urdf",
    "src/arm_description/urdf/Arm.urdf",
    "src/care_visibility_cdf/scripts/validate_visibility_oracle.py",
    "src/care_visibility_cdf/scripts/check_visibility_self_occlusion.py",
)
RUNTIME_HELPERS = GEOMETRY + (
    "src/egocentric_arm_planner/scripts/known_ground.py",
    "src/egocentric_arm_planner/scripts/compute_ee_workspace_bounds.py",
    "scripts/path_seed_geometry.py",
    "scripts/ray_prediction.py",
    "scripts/v24_return_model.py",
    "scripts/batched_body.py",
)
ROS_MARKERS = (
    b"accepted committed trajectory seq=",
    b"smooth look-ahead replan requested execution_stamp_ns=",
    b" started reason=",
    b"[SMOOTH_BUSY]",
    b"[MONITOR_REFUSAL] action=raw_not_resubmitted ",
    b"[PLAN_BLOCKED]",
    b"[PLAN_START_FAILED]",
    b"[F1_",
    b"[TRACKING_GRID_STAGE]",
    b"[TRACKING_STOP_SWEEP]",
    b"[EXECUTION_START_REFUSED]",
    b"[STOP_SWEEP_REFINED]",
    b"[EXECUTION_SEGMENT]",
    b"[LIVENESS_SAMPLE]",
    b"[LIVENESS_STALL]",
    b"[SMOOTH_REQUEST_RECEIPT]",
    b"[STATE_EVIDENCE_EXHAUSTED]",
    b"[STATE_EVIDENCE_NEXT_PLAN]",
    b"[WRIST_EVIDENCE]",
    b"[REPLACEMENT_BUDGET",
    b"[REPLACEMENT_COMMITTED]",
    b"[REPLACEMENT_CONTRACT",
    b"[REPLACEMENT_TERMINAL",
    b"[REPLACEMENT_RESULT]",
    b"[REPLACEMENT_DIRECTION_RAW]",
    b"[TASK_TERMINAL]",
    b"[TASK_DISPOSITION]",
)
REQUIRED_MEMBERS = (
    "logs/low_level_tracker.log",
    "run/tracker_summary.csv",
    "run/verification_outcome.csv",
    "run/local_planner_summary.csv",
    "run/committed_trajectory.csv",
    "run/candidate_vbc_summary.csv",
    "run/execution_vbc_summary.csv",
    "run/goal_stop_status.json",
    "run/waypoint_summary.csv",
    "run/geometry_observations.bag",
)
FILE_MANIFEST = "round2_evidence.json"


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    os.replace(stream.name, path)


def stream_sha(stream):
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()


def sha(path):
    with path.open("rb") as stream:
        return stream_sha(stream)


def verify_sha(path, expected):
    actual = sha(path)
    if actual != expected:
        raise ValueError(f"SHA256 mismatch for {path}: {actual} != {expected}")


def link(source, dest):
    """Use a real file at the destination even when the live collection used symlinks."""
    source = source.resolve(strict=True)
    if dest.exists():
        if not source.samefile(dest):
            verify_sha(dest, sha(source))
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, dest)
    except OSError as error:
        if error.errno != errno.EXDEV:
            raise
        shutil.copyfile(source, dest)


def raw_ros(projected, source):
    """Copy the original rosout lines needed for identity attribution and M10."""
    seen = set()
    lines = 0
    for path in sorted(source.glob("*/rosout.log*")):
        if not path.is_file() or path.resolve() in seen:
            continue
        seen.add(path.resolve())
        projected.parent.mkdir(parents=True, exist_ok=True)
        with path.open("rb") as stream, projected.open("ab") as dest:
            for line in stream:
                if b"] [topics: " in line and any(
                    marker in line for marker in ROS_MARKERS
                ):
                    dest.write(line)
                    lines += 1
    return dict(files=len(seen), selected_lines=lines)


def map_evidence(candidate_files, dest):
    """Read complete replies and compare raw bytes before reusing a compressed copy."""
    available = [p for p in candidate_files if p.is_file()]
    if not available:
        raise FileNotFoundError(f"No exact VBC map receipt for {dest.name}")
    source = available[0]
    unpack = gzip.open if source.suffix == ".gz" else open
    digest = hashlib.sha256()
    stamps = set()
    with unpack(source, "rb") as stream:
        for line in stream:
            digest.update(line)
            row = json.loads(line)
            stamp = int(row["trajectory_stamp_ns"])
            if (
                stamp in stamps
                or row.get("truncated")
                or not all(
                    k in row for k in ("points", "map_stamp_ns", "revision", "instance")
                )
            ):
                raise ValueError(
                    f"Incomplete or duplicate VBC map reply {source}: {stamp}"
                )
            stamps.add(stamp)
    if not stamps:
        raise ValueError(f"Empty VBC map receipt: {source}")
    checksum = digest.hexdigest()
    compressed = next((p for p in available if p.suffix == ".gz"), None)
    if compressed:
        with gzip.open(compressed, "rb") as stream:
            if stream_sha(stream) != checksum:
                raise ValueError(
                    f"Compressed map differs from the original: {compressed}"
                )
        link(compressed, dest)
    else:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with source.open("rb") as stream, dest.open("wb") as f:
            with gzip.GzipFile(filename="", mode="wb", fileobj=f, mtime=0) as gz:
                shutil.copyfileobj(stream, gz)
    return dict(raw_sha256=checksum, records=len(stamps))


def empty_execution_queries(zipped, result):
    if result.get('commits') != 0 or result.get('execution_vbc', {}).get('records') != 0:
        return None
    proof = {}
    for topic in ('committed_trajectory', 'execution_audit_identity', 'execution_vbc_summary'):
        name = 'run/' + topic + '.csv'
        if name not in zipped.namelist():
            return None
        payload = zipped.read(name)
        if (not payload.startswith((b'%time,', b'WARNING: no messages received'))
            or any(line[:1].isdigit() for line in payload.splitlines())):
            return None
        proof[name] = hashlib.sha256(payload).hexdigest()
    return dict(records=0, path=None, raw_sha256=None, availability='no_execution_queries',
                empty_original_streams_sha256=proof)


def reuse_core(legacy, new, tag):
    evidence = read(legacy / "evidence_manifest.json")
    if evidence["tag"] != tag:
        raise ValueError(f"Wrong baseline manifest for {tag}")
    for relative, expected in evidence["files"].items():
        verify_sha(legacy / relative, expected)
    for p in sorted(legacy.rglob("*")):
        if p.is_file():
            link(p, new / p.relative_to(legacy))
    return evidence


def check_case(case):
    manifest = read(case / FILE_MANIFEST)
    for relative, expected in manifest["files"].items():
        verify_sha(case / relative, expected)
    return manifest


def first(paths):
    return next((p for p in paths if p.is_file()), None)


def retain(workspace, old, output, tag):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", tag):
        raise ValueError(f"Invalid run tag: {tag}")
    target = output / "window_inputs" / tag
    if target.is_dir():
        return check_case(target)
    legacy = old / "window_inputs" / tag
    live = workspace / ".runtime_tmp" / tag
    local_receipt = Path("baseline/runs") / (tag + ".json")
    receipt_path = first(p / local_receipt for p in (legacy, live, workspace / STUDY))
    if receipt_path is None:
        raise FileNotFoundError(f"No run receipt for {tag}")
    receipt = read(receipt_path)
    if receipt["status"] != "COMPLETE":
        raise ValueError(
            f"{tag} is {receipt['status']}; rerun retention after completion"
        )
    if receipt["tag"] != tag:
        raise ValueError(f"Wrong run receipt for {tag}")
    study = workspace / STUDY
    real = live if (live / local_receipt).is_file() else study
    name = (
        f"CAREPlanner_C5_RESULT_phase_e_goal_{receipt['case']}_{receipt['batch']}.zip"
    )
    archive_name = RUNTIME / name
    body_name = tag + "_whole_body.json"
    body_file = first(
        p / body_name
        for p in (
            output / "repeated_body",
            old / "baseline_audit",
            old / "repeated_body",
        )
    )
    with tempfile.TemporaryDirectory(prefix=".collect-", dir=output) as tmpdir:
        tmp = Path(tmpdir)
        case = tmp / "inputs/window_inputs" / tag
        reference = None
        if (legacy / "evidence_manifest.json").is_file():
            reuse_core(legacy, case, tag)
            reference = dict(
                relative_to_round2=os.path.relpath(legacy, output),
                evidence_manifest_sha256=sha(legacy / "evidence_manifest.json"),
            )
        else:
            scratch = tmp / ".runtime_tmp/c612metrics" / tag
            events = extract(workspace, tag, real, scratch)
            keep_inputs(
                tmp,
                tmp / "inputs",
                {
                    tag: dict(
                        summary=dict(input=dict(archive=str(real / archive_name))),
                        timing_log=events,
                    )
                },
            )
        archive = case / archive_name
        verify_sha(archive, receipt["result"]["archive_sha256"])
        with ZipFile(archive) as zipped:
            from replacement_trace import records
            replacement_count=len(records(zipped))
            for member in REQUIRED_MEMBERS:
                if zipped.getinfo(member).file_size <= 0:
                    raise ValueError(f"Empty required member in {tag}: {member}")
            with zipped.open("run/geometry_observations.bag") as stream:
                bag_sha = stream_sha(stream)
            no_exec = empty_execution_queries(zipped, receipt['result'])
        required = [
            case / "native_tracker_events.log",
            case / "deployment.json",
            case / CASES / (tag + "_observation.jsonl"),
        ]
        for p in required:
            if not p.is_file() or not p.stat().st_size:
                raise FileNotFoundError(p)
        maps = {}
        for node in NODES:
            filename = tag + "." + node + ".jsonl.gz"
            recorded = Path(
                receipt["actual_environment"]["CARE_AUDIT_MAP_EVIDENCE"]
                + "."
                + node
                + ".jsonl"
            )
            candidates = [
                recorded,
                Path(str(recorded) + ".gz"),
                output / "map_receipts" / filename,
            ]
            candidates.extend(sorted(output.glob("a3*/map_receipts/" + filename)))
            candidates.extend(
                sorted(output.glob("a3*/individual/*/map_receipts/" + filename))
            )
            relative = Path("receipts") / ("map.jsonl." + node + ".jsonl.gz")
            if node == NODES[1] and no_exec and not any(p.is_file() for p in candidates):
                maps[node] = no_exec
                continue
            maps[node] = dict(
                path=str(relative), **map_evidence(candidates, case / relative)
            )

        # Historical baseline outputs retained full rosout in two locations depending on tag.
        logs = CASES / (tag + "_ros_logs")
        projection = raw_ros(case / logs / "retained/rosout.log", real / logs)
        env = receipt["actual_environment"]
        for key, val in env.items():
            if key.endswith("_RECEIPT") or key == "CARE_BACKEND_AUDIT_FILE":
                p = Path(val)
                if p.is_file():
                    link(p, case / "receipts" / (key + p.suffix))
        runtime_signature = Path("baseline/versions") / tag / "runtime_sha256.json"
        link(Path(receipt["runtime_manifest"]), case / runtime_signature)
        deployed = read(case / "deployment.json")
        expected_sources = read(case / runtime_signature)
        protocol = first(p / "protocol.json" for p in (real, study))
        verify_sha(protocol, deployed["benchmark_protocol_sha256"])
        link(protocol, case / "protocol.json")
        for relative in GEOMETRY:
            src = first(p / RUNTIME / relative for p in (real, study))
            verify_sha(src, expected_sources["runtime/" + relative])
            link(src, case / RUNTIME / relative)

        adapter_name = (
            RUNTIME
            / "logs/c5_5_vbc_gcdf_regime"
            / ("phase_e_goal_" + receipt["case"] + "_" + receipt["batch"])
            / "run/valid_interval_rays.jsonl"
        )
        adapter = first(p / adapter_name for p in (real, study))
        if adapter:
            link(adapter, case / adapter_name)
        if body_file:
            body = read(body_file)
            if (
                body["raw_bag_source"]["sha256"] != bag_sha
                or body["archive_sha256"] != receipt["result"]["archive_sha256"]
            ):
                raise ValueError(f"Body report refers to a different recording: {tag}")
            link(body_file, case / "receipts/recorded_body_pairing.json")
        if not adapter and not body_file:
            raise FileNotFoundError(f"No measured-packet pairing evidence for {tag}")
        files = {
            str(p.relative_to(case)): sha(p)
            for p in sorted(case.rglob("*"))
            if p.is_file()
        }
        manifest = dict(
            tag=tag,
            legacy=reference,
            archive=str(archive_name),
            archive_sha256=receipt["result"]["archive_sha256"],
            raw_bag_sha256=bag_sha,
            run_receipt=str(local_receipt),
            native_tracker="native_tracker_events.log",
            retained_rosout=projection,
            replacement_trace_records=replacement_count,
            map_receipts=maps,
            tof_pairing="adapter"
            if adapter
            else "original_report_with_matching_archive_and_bag",
            adapter=str(adapter_name) if adapter else None,
            runtime_signature=str(runtime_signature),
            files=files,
        )
        write(case / FILE_MANIFEST, manifest)
        target.parent.mkdir(parents=True, exist_ok=True)
        os.rename(case, target)
    return manifest


def expose_replay_inputs(output, tag, manifest, verify_only=False):
    case = output / "window_inputs" / tag
    equivalents = {
        output / "map_receipts" / (tag + "." + node + ".jsonl.gz"): case / item["path"]
        for node, item in manifest["map_receipts"].items()
        if item.get('path') is not None
    }
    if not manifest["retained_rosout"]["files"]:
        # The original clutter run retained normalized native events before its full rotations
        # were compacted. A3 can parse these exact native acceptance lines with its ROS clock.
        normalized = (
            case / CASES / (tag + "_ros_logs") / "retained-native-projection/rosout.log"
        )
        equivalents[normalized] = case / "native_tracker_events.log"
    body = case / "receipts/recorded_body_pairing.json"
    if body.is_file():
        equivalents[output / "repeated_body" / (tag + "_whole_body.json")] = body
    for dest, source in equivalents.items():
        if verify_only:
            verify_sha(dest, manifest["files"][str(source.relative_to(case))])
        else:
            link(source, dest)


def deployment_receipts(workspace, output, tag):
    # Actual worker, client and R1 startup attestations use two layouts in these campaigns.
    live = workspace / ".runtime_tmp" / tag / "receipts"
    historic = workspace / STUDY / "deployment_receipts" / tag
    stored = {}
    for kind, historic_name in (
        ("r1", "r1"),
        ("client", "client"),
        ("gpu", "gpu_startup"),
    ):
        dest = output / "deployment_receipts" / tag / (kind + ".json")
        source = first(
            (live / (kind + ".json"), historic / (historic_name + ".json"), dest)
        )
        if source:
            link(source, dest)
            stored[str(dest.relative_to(output))] = sha(dest)
    return stored


def replay_runtime(workspace, output, cases):
    # A3 and endpoint kinematics import helpers from a common frozen benchmark layout.
    # Save each helper once, verified against the run's signed runtime file list.
    dest = output / "replay_runtime"
    sources = [
        read(case / "baseline/versions" / case.name / "runtime_sha256.json")
        for case in cases
    ]
    checksums = {}
    for relative in RUNTIME_HELPERS:
        expected = {sig["runtime/" + relative] for sig in sources}
        if len(expected) != 1:
            raise ValueError(
                f"Replay geometry differs across retained runs: {relative}"
            )
        target = dest / relative
        source = first(
            (
                target,
                workspace / STUDY / RUNTIME / relative,
                cases[0] / RUNTIME / relative,
            )
        )
        verify_sha(source, expected.pop())
        link(source, target)
        checksums[str(target.relative_to(output))] = sha(target)
    return checksums


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--tags", nargs="+")
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify existing windows without collecting",
    )
    args = parser.parse_args()
    workspace = args.workspace.resolve()
    base = workspace / STUDY / "task_sweep_handoff"
    old = (args.baseline or base / "612").resolve()
    out = (args.output or base / "612_round2").resolve()
    out.mkdir(parents=True, exist_ok=True)
    if args.tags:
        tags = list(dict.fromkeys(args.tags))
    elif args.verify:
        tags = []  # Read the pinned tag list under the index lock.
    else:
        tags = sorted(
            {p.name for p in (old / "window_inputs").iterdir()}
            | {
                p.name
                for p in (workspace / ".runtime_tmp").glob("c612[ad]*")
                if p.is_dir() and re.fullmatch(r"c612[ad](clutter|empty)[1-3]", p.name)
            }
        )
    with (out / ".retention.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        old_index = out / "retention_manifest.json"
        index = read(old_index) if old_index.is_file() else {}
        if args.verify and not index:
            parser.error("Verification requires retention_manifest.json")
        if args.verify and not args.tags:
            tags = sorted(index["windows"])
        failures = {}
        receipts = index.get("deployment_receipts_sha256", {})
        for tag in tags:
            try:
                if not re.fullmatch(r"[A-Za-z0-9_-]+", tag):
                    raise ValueError(f"Invalid run tag: {tag}")
                case = out / "window_inputs" / tag
                if tag in index.get("windows", {}):
                    verify_sha(
                        case / FILE_MANIFEST, index["windows"][tag]["manifest_sha256"]
                    )
                report = (
                    check_case(case)
                    if args.verify
                    else retain(workspace, old, out, tag)
                )
                expose_replay_inputs(out, tag, report, args.verify)
                if args.verify:
                    if tag not in index["windows"]:
                        raise ValueError(f"Run is absent from the signed index: {tag}")
                    legacy = report["legacy"]
                    if legacy:
                        upstream = out / legacy["relative_to_round2"] / "evidence_manifest.json"
                        if upstream.is_file():
                            verify_sha(upstream, legacy["evidence_manifest_sha256"])
                    for relative, expected in receipts[tag].items():
                        verify_sha(out / relative, expected)
                else:
                    receipts[tag] = deployment_receipts(workspace, out, tag)
                print(
                    f"{tag} {report['archive_sha256']} {report['tof_pairing']}",
                    flush=True,
                )
            except (ValueError, OSError, KeyError) as error:
                failures[tag] = str(error)
                print(f"{tag} ERROR {error}", flush=True)
        if args.verify:
            for relative, expected in index["replay_runtime_sha256"].items():
                verify_sha(out / relative, expected)
            return bool(failures)
        windows = dict(index.get("windows", {}))
        if failures.keys() & windows.keys():
            # Preserve a previously signed index on a checksum/identity failure.
            return True
        for tag in sorted(set(tags) - failures.keys()):
            path = out / "window_inputs" / tag / FILE_MANIFEST
            report = read(path)
            windows[report["tag"]] = dict(
                manifest=str(path.relative_to(out)),
                manifest_sha256=sha(path),
                archive_sha256=report["archive_sha256"],
                legacy=report["legacy"],
                tof_pairing=report["tof_pairing"],
                map_records={
                    k: v["records"] for k, v in report["map_receipts"].items()
                },
            )
        cases = [out / "window_inputs" / tag for tag in sorted(windows)]
        shared = replay_runtime(workspace, out, cases) if cases else {}
        write(
            old_index,
            dict(
                windows=windows,
                deployment_receipts_sha256=receipts,
                replay_runtime_sha256=shared,
                replay=dict(
                    inputs="window_inputs",
                    maps="map_receipts",
                    geometry_bag="run/geometry_observations.bag inside each signed archive",
                    body_pairing="window_inputs/<tag>/receipts/recorded_body_pairing.json",
                    restore_common_geometry={
                        "from": "replay_runtime",
                        "to_workspace": str(STUDY / RUNTIME),
                    },
                    old_windows="legacy.relative_to_round2 resolves the existing 612 archive",
                ),
            ),
        )
        return bool(failures)


if __name__ == "__main__":
    raise SystemExit(main())

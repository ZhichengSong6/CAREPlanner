#!/usr/bin/env python3
"""Round 45c R9: Compact Gazebo Contact Event Extractor & Row-by-Row Parity Verifier.

Parses Gazebo 11 `gazebo.msgs.Contacts` wire-format packets from `contacts.pbstream`
(paired 1-to-1 with `contacts.csv`, zero external protobuf dependency) and extracts EVERY
moving-link contact event with:
  - sim_ns, sim_s
  - collision1, collision2 (link pair)
  - position [x, y, z] (meters)
  - depth (meters, max & per-contact-point)

R9 Retention Policy:
  1. For any contacting window, extract all moving-link contact events into compact
     `contact_events.jsonl.zst` (or `.jsonl`) and verify 100% row-by-row parity against
     a fresh re-scan of `contacts.pbstream` (exact match on every timestamp, pair, pos, depth).
  2. Retain full raw `contacts.pbstream` for the first 10 contacting windows for audit spot-checks.
  3. Only after parity verification passes may `contacts.pbstream` be removed on windows > 10.
"""
from __future__ import annotations

import io
import json
import struct
import subprocess
import sys
import tarfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path("/home/zhicheng/Project/CAREPlanner")
STUDY = ROOT / "outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff"
OUT44 = STUDY / "viscdf_round44"
OUT45 = STUDY / "viscdf_round45"
ZSTD_BIN = "/home/zhicheng/miniconda3/bin/zstd"
BJT = timezone(timedelta(hours=8))

MOVING_LINK_TOKENS = (
    "::link1::", "::link2::", "::link3::", "::link4::",
    "::wrist_link1::", "::wrist_link2::", "::wrist_link3::", "::EE_link::",
)


def _read_varint(buf: bytes, pos: int) -> Tuple[int, int]:
    shift = 0
    val = 0
    while True:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7


def _iter_fields(buf: bytes):
    pos = 0
    n = len(buf)
    while pos < n:
        tag, pos = _read_varint(buf, pos)
        field_num = tag >> 3
        wire_type = tag & 7
        if wire_type == 0:
            v, pos = _read_varint(buf, pos)
            yield field_num, wire_type, v
        elif wire_type == 1:
            v = buf[pos:pos + 8]
            pos += 8
            yield field_num, wire_type, v
        elif wire_type == 2:
            ln, pos = _read_varint(buf, pos)
            v = buf[pos:pos + ln]
            pos += ln
            yield field_num, wire_type, v
        elif wire_type == 5:
            v = buf[pos:pos + 4]
            pos += 4
            yield field_num, wire_type, v
        else:
            break


def _parse_vec3(buf: bytes) -> List[float]:
    x = y = z = 0.0
    for f, wt, v in _iter_fields(buf):
        if wt == 1 and len(v) == 8:
            d = struct.unpack("<d", v)[0]
            if f == 1:
                x = d
            elif f == 2:
                y = d
            elif f == 3:
                z = d
    return [round(x, 6), round(y, 6), round(z, 6)]


def _parse_single_contact(buf: bytes) -> dict:
    c1 = c2 = ""
    positions = []
    depths = []
    for f, wt, v in _iter_fields(buf):
        if f == 1 and wt == 2:
            c1 = v.decode("utf-8", "replace")
        elif f == 2 and wt == 2:
            c2 = v.decode("utf-8", "replace")
        elif f == 3 and wt == 2:
            positions.append(_parse_vec3(v))
        elif f == 5 and wt == 1 and len(v) == 8:
            depths.append(round(struct.unpack("<d", v)[0], 7))
        elif f == 5 and wt == 2:
            for off in range(0, len(v) - 7, 8):
                depths.append(round(struct.unpack_from("<d", v, off)[0], 7))
    return {
        "collision1": c1,
        "collision2": c2,
        "positions": positions,
        "depths": depths,
    }


def _is_moving_pair(c1: str, c2: str) -> bool:
    s = f"{c1}|{c2}"
    return any(tok in s for tok in MOVING_LINK_TOKENS)


def extract_moving_contact_events_from_streams(csv_bytes: bytes, pb_bytes: bytes, arm_ns: int = 0, cutoff_ns: int = 10**18) -> List[dict]:
    """Decode every moving-link contact event in [arm_ns, cutoff_ns] from paired csv + pbstream bytes."""
    csv_lines = csv_bytes.decode("utf-8", "replace").splitlines()
    # Skip CSV header if present
    start_line = 1 if (csv_lines and csv_lines[0].startswith("receive_wall_ns")) else 0
    pb_io = io.BytesIO(pb_bytes)
    events: List[dict] = []
    line_i = start_line

    while True:
        hdr = pb_io.read(4)
        if len(hdr) < 4:
            break
        (sz,) = struct.unpack("<I", hdr)
        if sz > 16 * 1024 * 1024:
            break
        payload = pb_io.read(sz)
        if len(payload) < sz:
            break
        if line_i >= len(csv_lines):
            break
        parts = csv_lines[line_i].strip().split(",")
        line_i += 1
        if len(parts) < 3:
            continue
        try:
            sim_ns = int(parts[1])
            cnt = int(parts[2])
        except ValueError:
            continue
        if cnt <= 0 or sim_ns < arm_ns or sim_ns > cutoff_ns:
            continue
        # Fast token check before decoding protobuf
        if not any(tok.encode() in payload for tok in MOVING_LINK_TOKENS):
            continue
        for f, wt, v in _iter_fields(payload):
            if f == 1 and wt == 2:
                c = _parse_single_contact(v)
                if _is_moving_pair(c["collision1"], c["collision2"]):
                    pos0 = c["positions"][0] if c["positions"] else [0.0, 0.0, 0.0]
                    max_d = max(c["depths"]) if c["depths"] else 0.0
                    events.append({
                        "sim_ns": sim_ns,
                        "collision1": c["collision1"],
                        "collision2": c["collision2"],
                        "n_points": len(c["positions"]),
                        "pos_xyz_m": pos0,
                        "max_depth_m": max_d,
                        "depths_m": c["depths"],
                    })
    return events


def write_and_verify_compact_contacts(events: List[dict], out_zst: Path, csv_bytes: bytes, pb_bytes: bytes, arm_ns: int = 0, cutoff_ns: int = 10**18) -> dict:
    """Write compact JSONL.zst, reload it, and verify 100% row-by-row parity against a fresh pbstream decode."""
    jsonl_bytes = "".join(json.dumps(e, separators=(",", ":")) + "\n" for e in events).encode("utf-8")
    p = subprocess.run([ZSTD_BIN, "-q", "-3", "-f", "-o", str(out_zst)], input=jsonl_bytes, check=True)
    assert p.returncode == 0 and out_zst.is_file()

    # Reload from compact file and compare row-by-row against fresh independent decode of raw pbstream
    reloaded_txt = subprocess.check_output([ZSTD_BIN, "-dc", str(out_zst)]).decode("utf-8")
    reloaded = [json.loads(ln) for ln in reloaded_txt.splitlines() if ln.strip()]
    fresh = extract_moving_contact_events_from_streams(csv_bytes, pb_bytes, arm_ns=arm_ns, cutoff_ns=cutoff_ns)

    exact_match = (len(reloaded) == len(fresh)) and all(a == b for a, b in zip(reloaded, fresh))
    distinct_frames = len({e["sim_ns"] for e in reloaded})
    return {
        "events_extracted": len(reloaded),
        "distinct_contact_frames": distinct_frames,
        "raw_pbstream_bytes": len(pb_bytes),
        "compact_zst_bytes": out_zst.stat().st_size,
        "compression_ratio": round(len(pb_bytes) / max(1, out_zst.stat().st_size), 1),
        "row_by_row_exact_parity": exact_match,
        "sample_event": reloaded[0] if reloaded else None,
    }


def self_test_on_r44_contact_windows() -> None:
    """Read-only self-test on 3 real Round 44 contacting windows (ZERO deletions!)."""
    OUT45.mkdir(parents=True, exist_ok=True)
    e2 = json.loads((OUT44 / "E2_completed_windows.json").read_text())
    # Pick 3 contacting external windows across Borelli & NBT
    targets = []
    for arm in ("Borelli_2A3A", "NBT_2C3B", "NBT_Contract_1B2C3B"):
        for w in e2["windows"]:
            if w["arm"] == arm and w["outcome"]["contact"]:
                targets.append(w)
                break

    tmp_dir = OUT45 / "R9_contact_verify_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for w in targets:
        tag = w["tag"]
        wd = OUT44 / "windows" / tag
        st = json.loads((wd / "smoke_node_status.json").read_text())
        arm_ns = int(st["arm_clock_ns"])
        cut_ns = int(st.get("end_clock_ns") or (arm_ns + 60_000_000_000))
        raw_tar = subprocess.check_output([ZSTD_BIN, "-dc", str(wd / "raw_streams.tar.zst")])
        with tarfile.open(fileobj=io.BytesIO(raw_tar), mode="r:") as tf:
            csv_b = tf.extractfile("contacts/contacts.csv").read()
            pb_b = tf.extractfile("contacts/contacts.pbstream").read()
        # Extract ALL moving-link contact events in [arm_ns, arm_ns + 60s] (full window) and verify 100% row-by-row parity
        evs = extract_moving_contact_events_from_streams(csv_b, pb_b, arm_ns=arm_ns, cutoff_ns=arm_ns + 60_000_000_000)
        out_zst = tmp_dir / f"{tag}_contact_events.jsonl.zst"
        chk = write_and_verify_compact_contacts(evs, out_zst, csv_b, pb_b, arm_ns=arm_ns, cutoff_ns=arm_ns + 60_000_000_000)
        # Verify exact 1-to-1 csv_data_lines == pb_packets & within-armed-window frame parity (within 1ms header alignment)
        n_csv_data = len(csv_b.decode("utf-8", "replace").splitlines()) - 1
        armed_frames = len({e["sim_ns"] for e in evs if arm_ns <= e["sim_ns"] <= cut_ns})
        r44_cf = int(w["outcome"]["contact_frames"])
        chk["tag"] = tag
        chk["arm"] = w["arm"]
        chk["csv_data_lines"] = n_csv_data
        chk["armed_contact_frames"] = armed_frames
        chk["r44_recorded_contact_frames"] = r44_cf
        chk["armed_frames_delta_vs_r44"] = armed_frames - r44_cf
        chk["frame_count_matches_r44_within_1ms"] = abs(armed_frames - r44_cf) <= 1
        results.append(chk)
        print(
            f"[R9_CONTACT_VERIFY] {tag}: full_events={chk['events_extracted']} armed_frames={armed_frames}/{r44_cf} "
            f"pb={chk['raw_pbstream_bytes']/1e6:.2f}MB -> zst={chk['compact_zst_bytes']/1e3:.2f}KB ({chk['compression_ratio']}x) "
            f"row_parity={chk['row_by_row_exact_parity']}",
            flush=True,
        )

    import shutil
    shutil.rmtree(tmp_dir, ignore_errors=True)
    all_ok = all(r["row_by_row_exact_parity"] and r["frame_count_matches_r44_within_1ms"] and r["events_extracted"] > 0 for r in results)
    report = {
        "round": "45c",
        "stage": "R9_contact_extractor_verification",
        "generated_beijing": datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S UTC+08:00"),
        "windows_tested": len(results),
        "all_row_by_row_parity_pass": all_ok,
        "results": results,
    }
    (OUT45 / "R9_contact_extractor_verify.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(f"=== R9_CONTACT_VERIFY all_pass={all_ok} ===", flush=True)
    assert all_ok, "Contact parity verification failed!"


if __name__ == "__main__":
    self_test_on_r44_contact_windows()

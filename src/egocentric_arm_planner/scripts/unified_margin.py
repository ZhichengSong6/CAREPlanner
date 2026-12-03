"""Lookup for the measured-start and braking contract shared with the native verifier."""

import hashlib
import json
import math
import os
from collections import namedtuple
from pathlib import Path

JOINTS = ("joint1","joint2","joint3","joint4","wrist_joint1","wrist_joint2","wrist_joint3")
LINKS = ("link1","link2","link3","link4","wrist_link1","wrist_link2","wrist_link3")
EDGES = (1e-6,.01,.03,.08,.18,.4,1.,2.,4.,8.,16.)
R1_EDGES = (0.,.01,.02,.04,.06,.08,.10,.13,.18,.25,.30,.4,1.,2.,4.,8.,16.)
R1_SHA = "77d983bfbdcbcecf5f72c8be97666a6e0e602b6dc75782628e53a8d08a616193"
OLD_SHA = "fb9fc5df85b6f791aef9ea5e938b389e5de6d687d1c18354612b61f8dddb2c8b"
R2_DIAG_SHA = "28114faa380896d85c411ea14fcde75a48e288110ae401d76994db99a0ae0357"
H = .005
Margin = namedtuple("Margin", "e_m s_m r_m tau_s")


class UnsupportedSpeed(ValueError):
    """An empirical envelope is unavailable for this link and speed."""


class UnifiedMargin:
    def __init__(self, edges, rows, digest):
        self.edges = edges
        self.rows = rows
        self.sha256 = digest

    @classmethod
    def load(cls, path, urdf_path, joint_names, hard_floor_m=H):
        payload = Path(path).read_bytes()
        data = json.loads(payload)
        urdf_sha = hashlib.sha256(Path(urdf_path).read_bytes()).hexdigest()
        if (data["schema"] != "care_brake_start_v1" or data["urdf_sha256"] != urdf_sha
                or tuple(data["joint_names"]) != tuple(joint_names) or tuple(joint_names) != JOINTS
                or hard_floor_m != H or data["hard_floor_m"] != H
                or tuple(data["speed_upper_mps"]) not in (EDGES,R1_EDGES) or set(data["links"]) != set(LINKS)):
            raise ValueError("Unified calibration identity, floor, joint order or speed bins differ")
        edges = tuple(data["speed_upper_mps"])
        rows = {}
        for link in LINKS:
            row = data["links"][link]
            lever = tuple(row["lever_m"])
            maximum = row["max_calibrated_speed_mps"]
            if (len(lever) != len(JOINTS) or not all(math.isfinite(v) and v >= 0 for v in lever)
                    or not any(lever) or not math.isfinite(maximum) or not 0 <= maximum <= edges[-1]):
                raise ValueError("Invalid unified calibration domain for " + link)
            bins = []
            columns = [row[k] for k in ("e_m","s_m","r_m","tau_s")]
            if any(len(c) != len(edges) for c in columns):
                raise ValueError("Incomplete unified calibration bins for " + link)
            for b, values in enumerate(zip(*columns)):
                if any(v is None for v in values):
                    if b == 0 or edges[b-1] < maximum:
                        raise ValueError("Calibration missing in an advertised speed bin for " + link)
                    bins.append(None)
                    continue
                e, s, given, tau = values
                reserve = (H + e) + s
                if (not all(math.isfinite(v) and v >= 0 for v in values)
                        or abs(reserve - given) > 1e-12
                        or (bins and bins[-1] and (e < bins[-1].e_m or s < bins[-1].s_m))):
                    raise ValueError("Nonmonotone or inconsistent unified calibration for " + link)
                bins.append(Margin(e, s, reserve, tau))
            rows[link] = lever, maximum, tuple(bins)
        return cls(edges, rows, hashlib.sha256(payload).hexdigest())

    def at_speed(self, link, v):
        _, maximum, bins = self.rows[link]
        if not math.isfinite(v) or v < 0 or v > maximum:
            raise UnsupportedSpeed("unified speed outside calibration for " + link)
        for i, edge in enumerate(self.edges):
            if v <= edge and bins[i] is not None:
                return bins[i]
        raise UnsupportedSpeed("no measured bin for " + link)

    def at(self, link, dq):
        if len(dq) != len(JOINTS) or not all(map(math.isfinite,dq)):
            raise ValueError("Incomplete joint velocity")
        v = 0.0
        for lever, value in zip(self.rows[link][0], dq):
            v += lever * abs(value)
        return self.at_speed(link, v)


def runtime_table(path=None):
    """R1 is the default; the old table is explicitly diagnostic, never implicit."""
    chosen=Path(path or os.environ.get("CARE_BRAKE_START_ENVELOPE_FILE") or
        Path(__file__).resolve().parents[2]/"care_confidence_map/config/brake_start_envelope_r1.json")
    sha=hashlib.sha256(chosen.read_bytes()).hexdigest()
    old=os.environ.get("CARE_DIAGNOSTIC_RUN")=="true" and os.environ.get("CARE_DIAG_OLD_BRAKE_TABLE")=="true"
    r2=os.environ.get("CARE_DIAGNOSTIC_RUN")=="true" and os.environ.get("CARE_DIAG_VALIDATED_R2")=="true"
    if sha!=R1_SHA and not (sha==OLD_SHA and old) and not (sha==R2_DIAG_SHA and r2):
        raise ValueError("Unapproved brake table: old table requires CARE_DIAG_OLD_BRAKE_TABLE and CARE_DIAGNOSTIC_RUN")
    return chosen

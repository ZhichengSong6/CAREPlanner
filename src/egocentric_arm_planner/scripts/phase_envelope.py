"""Phase-conditioned measured envelope for the seven case014 collision links."""

import hashlib
import json
import math
from pathlib import Path

from unified_margin import EDGES, H, JOINTS, LINKS, Margin, UnsupportedSpeed


PHASES = ("hold", "start", "cruise", "decel", "brake")
ZERO_REFERENCE_RAD_S = 1e-10


def issued_phase_at(snapshot, table_sha, source_ns, decision_ns):
    """Decode the tracker's closed command history with the same bounds as native signing."""
    unavailable=(31,0,0,())
    if not isinstance(snapshot,str):return unavailable
    try:
        lines=snapshot.splitlines()
        version,identity,until,count=lines[0].split()
        if version!="issued_phase_v1" or identity!=table_sha or len(lines)-1!=int(count) or int(count)>1000:
            return unavailable
        if not 0<source_ns<=decision_ns<=int(until) or decision_ns-source_ns>50_000_000:
            return unavailable
        seq=[]
        for line in lines[1:]:
            fields=line.split();stamp,owner,mask=map(int,fields[:3]);q=tuple(map(float,fields[3:]))
            if (not 0<stamp<=int(until) or owner<0 or not 0<mask<=31 or len(q)!=7 or
                    not all(map(math.isfinite,q)) or (seq and stamp<=seq[-1][0])):
                return unavailable
            seq.append((stamp,owner,mask,q))
        preceding=[r for r in seq if r[0]<=source_ns]
        if not preceding:return unavailable
        last,owner,mask,q=preceding[-1]
        if source_ns-last>50_000_000:return unavailable
        for stamp,signed_owner,next_mask,target in seq:
            if not last<stamp<=decision_ns:continue
            if stamp-last>50_000_000 or (mask==next_mask==1 and q!=target):return unavailable
            last,owner,q=stamp,signed_owner,target
            mask|=next_mask
        return (mask,last,owner,q) if decision_ns-last<=50_000_000 else unavailable
    except (ArithmeticError,IndexError,TypeError,ValueError):
        return unavailable


def classify_reference_phases(times_s, velocities, t_settle, t_start, *, brake_from=None,
                              prior_hold=False):
    """Classify a signed, time-ordered reference. Unfinished acceleration belongs to start."""
    import numpy as np

    ts = np.asarray(times_s, dtype=float)
    dq = np.asarray(velocities, dtype=float)
    if not len(ts) or dq.shape != (len(ts), 7) or np.any(np.diff(ts) <= 0):
        raise ValueError("Time-ordered seven-axis reference required")
    if not np.isfinite(dq).all() or not np.isfinite(ts).all():
        raise ValueError("Nonfinite reference")
    speed = np.max(np.abs(dq), axis=1)
    moving = speed > ZERO_REFERENCE_RAD_S
    # The physical start neighbourhood is retained through any subsequent
    # acceleration. At an ambiguous mixed-axis transition use all motion rows
    # when certifying a continuous interval, as opposed to selecting an easier row.
    zero_at = ts[0] - t_settle if prior_hold else ts[0]
    motion_at, previous = ts[0], 0.
    out = []
    for i, (t, s, moves) in enumerate(zip(ts, speed, moving)):
        if brake_from is not None and t >= brake_from:
            out.append("brake")
            continue
        if not moves:
            if i and moving[i-1]:
                zero_at = t
            phase = "hold" if t - zero_at >= t_settle - 1e-12 else "decel"
        else:
            if not i or not moving[i-1]:
                motion_at = t
            if s < previous - ZERO_REFERENCE_RAD_S:
                phase = "decel"
            elif t - motion_at < t_start or s > previous + ZERO_REFERENCE_RAD_S:
                phase = "start"
            else:
                phase = "cruise"
        previous = s
        out.append(phase)
    return out


class PhaseEnvelope:
    def __init__(self, data, digest):
        self.data = data
        self.rows = data["links"]
        self.edges = tuple(data["speed_upper_mps"])
        self.sha256 = digest
        self.t_settle_s = data["T_settle_s"]
        self.t_start_s = data["T_start_s"]

    @classmethod
    def load(cls, path, urdf_path, joint_names, hard_floor_m=H):
        raw = Path(path).read_bytes()
        data = json.loads(raw)
        if (data.get("schema") != "care_phase_envelope_v1" or hard_floor_m != H
                or data["hard_floor_m"] != H or tuple(data["joint_names"]) != tuple(joint_names)
                or tuple(joint_names) != JOINTS or tuple(data["speed_upper_mps"]) != EDGES
                or set(data["links"]) != set(LINKS)
                or hashlib.sha256(Path(urdf_path).read_bytes()).hexdigest() != data["urdf_sha256"]):
            raise ValueError("Phase envelope identity mismatch")
        if any(not math.isfinite(data[k]) or data[k] <= 0 for k in ("T_settle_s", "T_start_s")):
            raise ValueError("Invalid measured phase durations")
        for link in LINKS:
            item = data["links"][link]
            if (len(item["lever_m"]) != 7 or not all(math.isfinite(x) and x >= 0 for x in item["lever_m"])
                    or not 0 < item["max_calibrated_speed_mps"] <= EDGES[-1]
                    or set(item["phases"]) != set(PHASES)):
                raise ValueError("Invalid phase link parameters")
            for phase in PHASES:
                rows = item["phases"][phase]
                if len(rows) != len(EDGES):
                    raise ValueError("Incomplete phase bins")
                previous = (0., 0.)
                for i, row in enumerate(rows):
                    if row is None:
                        continue
                    e, s, r, tau = (row[k] for k in ("e_m", "s_m", "r_m", "tau_s"))
                    if (not all(math.isfinite(x) and x >= 0 for x in (e,s,r,tau))
                            or abs((H+e)+s-r) > 1e-12 or e < previous[0] or s < previous[1]
                            or (phase=="hold" and (s != 0 or i != 0))):
                        raise ValueError("Invalid phase envelope bin")
                    previous = e, s
        return cls(data, hashlib.sha256(raw).hexdigest())

    def at_speed(self, link, speed, phase):
        if phase not in PHASES or not math.isfinite(speed) or speed < 0:
            raise ValueError("Invalid phase or speed")
        data = self.rows[link]
        if speed <= data["max_calibrated_speed_mps"]:
            for i, upper in enumerate(self.edges):
                if speed <= upper:
                    row = data["phases"][phase][i]
                    if row is not None:
                        return Margin(*(row[k] for k in ("e_m","s_m","r_m","tau_s")))
                    break
        raise UnsupportedSpeed(f"No empirical phase support for {link}/{phase} at {speed}")

    def at(self, link, dq, phase):
        if len(dq) != 7 or not all(map(math.isfinite, dq)):
            raise ValueError("Incomplete joint velocity")
        speed = sum(a * abs(v) for a,v in zip(self.rows[link]["lever_m"],dq))
        return self.at_speed(link, speed, phase)


def signed_phase_spans(knots, t_settle, t_start):
    """Closed phase spans for the same seven-axis polynomial used by the native tracker."""
    import numpy as np

    if len(knots)==0 or min(t_settle,t_start)<=0:
        raise ValueError("Missing signed curve or measured transition duration")
    origin=knots[0]["t_s"]
    zero_at=motion_at=origin
    last_moving=False
    spans=[]

    def append(lo,hi,roles):
        if spans and spans[-1][1]==lo and spans[-1][2]==roles:
            spans[-1]=(spans[-1][0],hi,roles)
        else:
            spans.append((lo,hi,roles))

    for a,b in zip(knots,knots[1:]):
        ta,tb=a["t_s"],b["t_s"]
        h=tb-ta
        if not h>0:
            raise ValueError("Non-increasing signed phase clock")
        delta=np.asarray(b["q"],dtype=float)-a["q"]
        va=np.asarray(a["v"],dtype=float)
        vb=np.asarray(b["v"],dtype=float)
        curve=h*(va-vb)/8. if np.all(np.abs(delta-.5*h*(va+vb))<=1e-9) else np.zeros(7)
        u=(delta+4.*curve)/h
        v=(delta-4.*curve)/h
        d=v-u
        if u.shape!=(7,) or not np.isfinite(u).all() or not np.isfinite(v).all():
            raise ValueError("Nonfinite or incomplete signed velocities")
        nz=np.flatnonzero(d!=0.)
        cuts=-u[nz]/d[nz]
        cuts=np.unique(np.r_[0.,cuts[(cuts>0.)&(cuts<1.)],1.])
        for left,right in zip(cuts,cuts[1:]):
            lo=ta if left==0 else ta+h*left
            hi=tb if right==1 else ta+h*right
            x,y=u+left*d,u+right*d
            moving=max(np.abs(x).max(),np.abs(y).max())>ZERO_REFERENCE_RAD_S
            if not moving:
                if last_moving:
                    zero_at=lo
                change=zero_at+t_settle
                if lo<change:
                    append(lo,min(hi,change),("decel",))
                if hi>=change:
                    append(max(lo,change),hi,("hold",))
            else:
                if not last_moving:
                    motion_at=lo
                diff=np.abs(y)-np.abs(x)
                roles=tuple(p for p,ok in (("start",diff.max()>ZERO_REFERENCE_RAD_S),
                           ("decel",diff.min() < -ZERO_REFERENCE_RAD_S)) if ok)
                if roles:
                    append(lo,hi,roles)
                else:
                    change=motion_at+t_start
                    if lo<change:
                        append(lo,min(hi,change),("start",))
                    if hi>=change:
                        append(max(lo,change),hi,("cruise",))
            last_moving=moving
    return spans or [(origin,origin,("decel",))]


def covering_phases(spans, lo, hi):
    if not spans or not math.isfinite(lo) or not math.isfinite(hi) or hi<lo:
        raise ValueError("Invalid phase interval")
    if lo<spans[0][0]-1e-9 or hi>spans[-1][1]+1e-9:
        return PHASES
    roles={p for l,h,phases in spans if l<=hi+1e-12 and h>=lo-1e-12 for p in phases}
    return tuple(p for p in PHASES if p in roles) or PHASES


def covering_final_hold(knots, lo, hi, t_settle, t_start):
    """Include the owner's constant terminal reference after its last signed knot."""
    if hi<=knots[-1]["t_s"]:
        return covering_phases(signed_phase_spans(knots,t_settle,t_start),lo,hi)
    held=dict(t_s=max(hi,knots[-1]["t_s"]+t_settle),q=knots[-1]["q"],v=[0.]*7)
    return covering_phases(signed_phase_spans([*knots,held],t_settle,t_start),lo,hi)

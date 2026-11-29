"""Measure a frozen signed reference, the live control stream and independent ODE geometry."""
from pathlib import Path
import sys

import numpy as np

from brake_start_envelope import geometry, physical_command_times, physics_slice
from brake_start_trials import EDGES, MODEL, read
from calibrate_tracking_envelope import displacements, sha
from h2_phase_history import series

W = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(W / "src/egocentric_arm_planner/scripts"))
from phase_envelope import PHASES, classify_reference_phases
from unified_margin import LINKS


def native_stop(rec):
    """Match actual commanded braking to the motion owner, including an earlier native veto."""
    tracker=[r for r in rec["tracker"] if r[1]==rec["execution_stamp_ns"] and r[0]>=rec["begin_ros_ns"]]
    stopped=[r for r in tracker if r[2] in ("STOPPING","STOPPED_HOLD")]
    if not stopped:
        raise ValueError("No token-matched control brake")
    first=stopped[0]
    preceding=first[0]<rec["trigger_ros_ns"]
    actual_trigger=first[0] if preceding else rec["trigger_ros_ns"]
    actual_end=next(r[0] for r in stopped if r[2]=="STOPPED_HOLD") if preceding else rec["settled_native_ros_ns"]
    last=next((r for r in reversed(tracker) if r[0]<first[0] and r[2]=="EXECUTING"),None)
    return dict(preempted_before_injection=preceding,scheduled_injection_ns=rec["trigger_ros_ns"],
            trigger_ns=actual_trigger,settled_ns=actual_end,first_brake_ns=first[0],
            first_brake_state=first[2],first_brake_source=first[4],execution_stamp_ns=rec["execution_stamp_ns"],
            last_executing=last,native_log_near_stop=[r for r in rec["native_log"] if abs(r[0]-first[0])<=20_000_000])


def signed_reference(knots, seconds):
    """Sample the tracker polynomial, including its linear fallback for nonintegral knots."""
    times = np.asarray([k["t_s"] for k in knots])
    q = np.asarray([k["q"] for k in knots])
    dq = np.asarray([k["v"] for k in knots])
    t = np.asarray(seconds, dtype=float)
    idx = np.clip(np.searchsorted(times, t, side="right")-1, 0, len(q)-2)
    h = np.diff(times)
    if np.any(h <= 0):
        raise ValueError("Unordered physical trial reference")
    delta = np.diff(q, axis=0)
    good = np.all(np.abs(delta - h[:,None]*(dq[1:]+dq[:-1])*.5) <= 1e-9, axis=1)
    c = np.where(good[:,None], h[:,None]*(dq[:-1]-dq[1:])/8., 0.)[idx]
    a = np.clip((t-times[idx])/h[idx], 0., 1.)[:,None]
    position = q[idx]+a*delta[idx]+4.*a*(1.-a)*c
    speed = (delta[idx]+(4.-8.*a)*c)/h[idx,None]
    for mask, edge in ((t<=times[0],0),(t>=times[-1],-1)):
        position[mask] = q[edge]
        speed[mask] = dq[edge]
    return position, speed


def phase_durations(root, sources):
    """Fit durations from training only; keep censored terminal transitions explicit."""
    latencies, settling, censor, preempted = [], [], [], []
    for cohort, path in sources:
        rec, _, _, _, phy = series(root, cohort, path)
        start = rec["begin_ros_ns"]
        actual=native_stop(rec)
        trigger = actual["trigger_ns"]
        moving = np.max(np.abs(phy["v"]),axis=1) > .001
        active = np.flatnonzero(moving & (phy["ns"] < trigger))
        if len(active):
            latencies.append((int(phy["ns"][active[0]])-start)*1e-9)
        if rec["kind"] != "planned_stop":
            continue
        terminal = start + round(rec["reference_knots"][-2]["t_s"]*1e9)
        if trigger<=terminal:
            preempted.append(dict(cohort=cohort.name,trial=rec["index"],terminal_ns=terminal,**actual))
            continue
        dwell = phy[(phy["ns"] >= terminal) & (phy["ns"] < trigger)]
        if not len(dwell):
            raise ValueError("No real planned hold samples")
        pending = np.flatnonzero(np.max(np.abs(dwell["v"]),axis=1)>.001)
        last = int(dwell["ns"][pending[-1]]+1_000_000) if len(pending) else terminal
        if trigger-last < 50_000_000:
            censor.append(dict(cohort=cohort.name,trial=rec["index"],
                        confirmed_dwell_s=(trigger-last)*1e-9,
                        observed_terminal_s=(trigger-terminal)*1e-9,
                        last_nonstationary_plus_confirmation_s=(last-terminal)*1e-9+.050))
        else:
            settling.append((last-terminal)*1e-9 + .050)
    if not latencies or not settling:
        raise ValueError("Need completed physical starts and planned stationary endpoints before freezing")
    # One complete tracker period above the longest observed transition (including its final 50ms).
    ceil_period = lambda s: float((np.floor(s*100.+1e-9)+1.)*.01)
    lower=max([max(settling)]+[r["last_nonstationary_plus_confirmation_s"] for r in censor])
    return dict(T_start_s=ceil_period(max(latencies)), T_settle_s=ceil_period(lower),
                max_start_s=max(latencies), max_confirmed_settle_s=max(settling),
                physical_start_count=len(latencies), planned_endpoint_count=len(settling)+len(censor)+len(preempted),
                planned_confirmed_count=len(settling), censored=censor,
                native_aborts_before_planned_endpoint=preempted,
                stationary_threshold_rad_s=.001, native_stationary_window_s=.05)


def add_max(table, t, values, phases, speeds, link, metric, role):
    bins = np.searchsorted(EDGES, speeds, side="left")
    for phase in np.unique(phases):
        phase_mask = phases == phase
        for b in np.unique(bins[phase_mask]):
            if b >= len(EDGES):
                raise ValueError("Observed beyond all recorded bins")
            ids = np.flatnonzero(phase_mask & (bins == b))
            i = ids[np.argmax(values[ids])]
            key = f"{link}/{phase}/{int(b)}/{metric}"
            row = table.setdefault(key,dict(value=-1.,n=0))
            row["n"] += len(ids)
            if values[i] > row["value"]:
                row.update(value=float(values[i]), stamp_ns=int(t[i]), v_mps=float(speeds[i]),role=role)


class ObservedStopDisplacement:
    """Certify the maximum radial material displacement in each enrolled bin, at real ODE steps."""
    def __init__(self,before,after,solids):
        self.before=before
        self.solids=solids
        self.path=np.stack((before,after),axis=1).reshape(-1,4,4)
        step=displacements(before,after,solids)[1]
        if len(step)>1:
            step[:-1]+=displacements(after[:-1],before[1:],solids)[1]
        self.upper=np.cumsum(step[::-1])[::-1]
        self.lower=displacements(before,np.broadcast_to(after[-1],before.shape),solids)[0]
        self.exact=np.zeros(len(step),dtype=bool)

    def per_bin(self,indices,phases,speeds):
        bins=np.searchsorted(EDGES,speeds,side="left")
        for phase in np.unique(phases):
            for b in np.unique(bins[phases==phase]):
                group=indices[(phases==phase)&(bins==b)]
                if phase=="hold":
                    continue
                # The terminal pose is a real lower witness. Any arc already
                # dominated by a witnessed or fully evaluated maximum cannot
                # change this cell's result. Refine all remaining origins.
                best=float(np.max(self.lower[group]))
                for i in group[np.argsort(-self.upper[group])]:
                    if self.upper[i] <= best:
                        break
                    if not self.exact[i]:
                        targets=self.path[2*i:]
                        lo,hi=displacements(np.broadcast_to(self.before[i],targets.shape),targets,self.solids)
                        self.lower[i]=np.max(lo)
                        self.upper[i]=max(self.lower[i],min(self.upper[i],np.max(hi)))
                        self.exact[i]=True
                    best=max(best,self.upper[i])
        return self.upper[indices].copy()


def measure(one):
    root, cohort, path, times, g1 = one
    rec, rt, ref, _, _ = series(root, cohort, path)
    archive = path.with_suffix(".npz")
    if sha(archive) != rec["raw_npz_sha256"]:
        raise ValueError("Physical/control source hash changed")
    z = np.load(archive)
    arrays = {k:z[k] for k in z}
    actual=native_stop(rec)
    start,trigger,native_end=rec["begin_ros_ns"],actual["trigger_ns"],actual["settled_ns"]
    adjusted=rec if not actual["preempted_before_injection"] else dict(rec,trigger_ros_ns=trigger,
                 settled_native_ros_ns=native_end,native_log=[])
    death = physical_command_times(adjusted, arrays)
    ph = physics_slice(cohort/"sessions"/rec["session"]/"physics.bin", min(start,trigger-50_000_000),
                       max(native_end,int(rt[-1])))
    if (np.any(ph["contacts"]) or np.any(arrays["plugin"][(arrays["plugin"][:,0]>=start)
            & (arrays["plugin"][:,0]<=native_end),1]!=1)):
        raise ValueError("Physical contact or native actuator fault")
    g, primitives = geometry(W/MODEL)
    t = ph["ns"]
    issued_t = arrays["ref"][:,0].astype("int64")
    issued_idx = np.searchsorted(issued_t,t,side="right")-1
    if np.any(issued_idx[t>=start]<0):
        raise ValueError("No valid reference source")
    issued_idx = np.maximum(0,issued_idx)
    issue_q = arrays["ref"][issued_idx,1:8]
    issue_v = arrays["ref"][issued_idx,8:15]
    if np.max(t[t>=start]-issued_t[issued_idx[t>=start]]) > 30_000_000:
        raise ValueError("Control reference evidence gap above 30 ms")
    seconds=(t-start).astype(float)*1e-9
    sq, sv=signed_reference(rec["reference_knots"],seconds)
    phases=np.array(classify_reference_phases(seconds,sv,times["T_settle_s"],
                      times["T_start_s"],prior_hold=False),dtype="U8")
    # At a newly armed zero knot an accepted motion can already be in flight.
    # No pre-start sample is counted as a settled terminal certificate.
    phases[t<=start]="start"
    first_stop=death["first_tracker_zero_ns"]
    pre_phases=phases.copy()
    phases[t>=first_stop]="brake"
    selected = (t>=start) & (t<=native_end)
    q_all=np.concatenate((ph["q"], ph["post_q"],sq,issue_q))
    pose=g.poses(LINKS,q_all)
    n=len(t)
    t_mask = np.flatnonzero(selected)
    source=np.flatnonzero((t>=trigger-50_000_000) & (t<=trigger))
    brake=np.flatnonzero((t>=first_stop) & (t<=native_end))
    if len(source)!=51 or not len(brake):
        raise ValueError("Missing delayed source or physical brake")
    grid=np.searchsorted(EDGES,0.)
    if grid!=0:
        raise ValueError("Missing stationary speed bin")
    terminal_index = 3 if len(rec["reference_knots"])==5 else None
    terminal_ns = start+round(rec["reference_knots"][terminal_index]["t_s"]*1e9) if terminal_index else None
    hold=(phases=="hold") & (t<first_stop)
    premature_hold = np.any(hold & (t < terminal_ns)) if terminal_ns is not None else np.any(hold)
    if premature_hold:
        raise ValueError("A hold requires an unchanged, planned terminal pose")
    caps=np.array([g1["links"][l]["max_calibrated_speed_mps"] for l in LINKS])
    lever=np.array([g1["links"][l]["lever_m"] for l in LINKS])
    phy_speed=np.maximum(np.abs(ph["v"])@lever.T,np.abs(ph["post_v"])@lever.T)
    issued_speed=np.abs(issue_v)@lever.T
    signed_speed=np.abs(sv)@lever.T
    exceeded=(phy_speed[t_mask] > caps[None,:])
    command_caps={}
    for stream,fields in (("desired",slice(1,8)),("limited",slice(1,8)),("plugin",slice(4,11))):
        rows=arrays[stream]
        active=(rows[:,0]>=start)&(rows[:,0]<=native_end)
        if not np.any(active):
            raise ValueError("Missing real "+stream+" velocity evidence")
        ratios=(np.abs(rows[active,fields])@lever.T)/caps
        command_caps[stream]=dict(samples=int(np.sum(active)),
            frames_above_cap=int(np.any(ratios>1.,axis=1).sum()),max_ratio=float(ratios.max()),
            max_rad_s_difference_if_joint_command_scaled_to_cap=float(np.abs(rows[active,fields]*
                         (1.-1./np.maximum(1.,ratios.max(axis=1)))[:,None]).max()))
    knots=rec["reference_knots"]
    # Midpoint interpolation on each segment has affine velocity, so either
    # endpoint limits the convex speed bound. Include explicitly copied velocities.
    kq=np.array([k["q"] for k in knots]);kv=np.array([k["v"] for k in knots]);kt=np.array([k["t_s"] for k in knots])
    h=np.diff(kt)[:,None];delta=np.diff(kq,axis=0)
    curve=np.where(np.all(np.abs(delta-.5*h*(kv[1:]+kv[:-1]))<=1e-9,axis=1)[:,None],
                   h*(kv[:-1]-kv[1:])/8.,0.)
    reference_caps=np.abs(np.vstack((kv[0],kv[-1],(delta+4.*curve)/h,(delta-4.*curve)/h)))@lever.T/caps
    table,hold_error={},{}
    old_checks={}
    control_ids=np.searchsorted(t,rt[(rt>=start)&(rt<=native_end)])
    jt=arrays["joint"]
    preceding=np.searchsorted(jt[:,0],t[control_ids],side="right")-1
    if np.any(preceding<0):
        raise ValueError("No source joint header at a G1 control tick")
    header_speed=np.abs(jt[preceding,8:15])@lever.T

    def old_check(link,metric,at,values,v,role):
        frozen=g1["links"][link]
        array=np.array([np.nan if x is None else x for x in frozen[metric+("_s" if metric=="tau" else "_m")]])
        b=np.searchsorted(EDGES,v,"left")
        supported=(b<len(EDGES)) & (v<=frozen["max_calibrated_speed_mps"])
        limits=array[np.minimum(b,len(array)-1)]
        supported &= np.isfinite(limits)
        exceed=supported & (values>limits+1e-10)
        key=link+"/"+metric
        ds=old_checks.setdefault(key,dict(queries=0,outside=0,exceeding=0,worst_excess=-1e6))
        ds["queries"]+=len(at);ds["outside"]+=int((~supported).sum());ds["exceeding"]+=int(exceed.sum())
        if np.any(supported):
            gap=np.where(supported,values-limits,-np.inf);j=int(np.argmax(gap))
            if gap[j]>ds["worst_excess"]:
                ds.update(worst_excess=float(gap[j]),role=role,stamp_ns=int(t[at[j]]),
                          value=float(values[j]),bound=float(limits[j]),speed_mps=float(v[j]))
    for il,link in enumerate(LINKS):
        solid=primitives[link]
        q0,q1,q_signed,q_issued=np.split(pose[link],4)
        raw=[]
        # Physical samples bracket every real 1 ms Gazebo integration step.
        for fk, role in ((q_signed,"signed_reference"),(q_issued,"issued_reference")):
            error=np.maximum(displacements(fk,q0,solid)[1],displacements(fk,q1,solid)[1])
            # The signed moving trajectory is retired as soon as native braking starts.
            if role=="signed_reference":
                error[t>=first_stop]=0.
            raw.append(error)
        err=np.maximum(*raw)
        # G1 used issued-vs-physical synchronous q, four distinct index roles.
        # Do not test that historical contract on H2's additional held-reference
        # age challenge and then call the result a G1 physical exceedance.
        old_e=displacements(q_issued[control_ids],q0[control_ids],solid)[1]
        vs=signed_speed[control_ids,il].copy()
        vs[t[control_ids]>=first_stop]=0.
        for role,v in (("signed_reference",vs),("issued_reference",issued_speed[control_ids,il]),
                 ("synchronous_physics",np.abs(ph["v"][control_ids])@lever[il]),
                 ("latest_joint_header",header_speed[:,il])):
            old_check(link,"e",control_ids,old_e,v,role)
        if np.any(hold):
            hold_error[link]=float(np.max(raw[0][hold]))
        # Before the first issued reference for this trajectory, any reference
        # from a preceding teleport/owner cannot be credited to this motion.
        accept=t_mask
        for role,v in (("signed_reference",signed_speed[:,il]),
                       ("issued_reference",issued_speed[:,il]),("measured",phy_speed[:,il])):
            speed=v.copy()
            if role=="signed_reference":
                speed[t>=first_stop]=0.
            # The hold row is indexed by zero reference. Physical movement is
            # counted separately as a domain or settling failure.
            speed[hold]=0.
            add_max(table,t[accept],err[accept],phases[accept],speed[accept],link,"e",role)

        # The total arc is an initial exclusion bound. The worst relevant
        # source is evaluated against actual future pre/post ODE poses.
        end=int(np.searchsorted(t,native_end))
        first=source[0]
        before=q0[first:end+1]
        after=q1[first:end+1]
        stop=ObservedStopDisplacement(before,after,solid)
        for role,v in (("source_measured",np.abs(ph["v"][source])@lever[il]),
                       ("source_signed",signed_speed[source,il])):
            old_s=stop.per_bin(source-first,np.full(len(source),"prior"),v)
            old_check(link,"s",source,old_s,v,role)
        stop_id=np.array([int(np.searchsorted(t,trigger))])
        previous_issue=np.searchsorted(issued_t,min(trigger,first_stop-1),side="right")-1
        previous_joint=np.searchsorted(jt[:,0],trigger,side="right")-1
        for role,v in (("synchronous_physics",np.abs(ph["v"][stop_id])@lever[il]),
                       ("signed_reference",signed_speed[stop_id,il]),
                       ("issued_reference",np.atleast_1d(np.abs(arrays["ref"][previous_issue,8:15])@lever[il])),
                       ("latest_joint_header",np.atleast_1d(np.abs(jt[previous_joint,8:15])@lever[il]))):
            old_check(link,"s",stop_id,stop.per_bin(stop_id-first,np.array(["trigger"]),v),v,role)
            old_check(link,"tau",stop_id,np.array([death["tau_s"]]),v,role)
        for ix,ps,speeds in (
            (source,pre_phases[source],(("signed_reference",signed_speed[source,il]),
                ("issued_reference",issued_speed[np.minimum(source,np.searchsorted(t,first_stop)-1),il]),
                ("measured",phy_speed[source,il]))),
            (brake,np.full(len(brake),"brake"),(("signed_zero",np.zeros(len(brake))),
                ("measured",phy_speed[brake,il])))):
            for role,v in speeds:
                v=v.copy()
                holding=ps=="hold"
                v[holding]=0.
                vals=stop.per_bin(ix-first,ps,v)
                vals[holding]=0.
                add_max(table,t[ix],vals,ps,v,link,"s",role)
                add_max(table,t[ix],np.full(len(ix),death["tau_s"]),ps,v,link,"tau",role)
    geom_error = (int(np.sum(np.max(np.abs(ph["v"][hold]),axis=1)>.001)) if np.any(hold) else 0)
    return dict(cohort=cohort.name,index=rec["index"],kind=rec["kind"],begin_ns=start,stop_receipt=actual,
                trigger_ns=trigger,terminal_ns=terminal_ns,settled_ns=native_end,
                input_sha256=sha(path),control_sha256=rec["raw_npz_sha256"],stats=table,
                command_caps=command_caps,max_signed_cap_ratio=float(reference_caps.max()),
                parent_g1_physical_checks=old_checks,
                physics_samples=len(t_mask),max_physical_mps=dict(zip(LINKS,phy_speed[t_mask].max(axis=0).tolist())),
                physical_over_cap_frames=int(np.any(exceeded,axis=1).sum()),
                physical_over_1p05_cap_frames=int(np.any(phy_speed[t_mask]>1.05*caps,axis=1).sum()),
                fixed_goal_hold_frames=int(np.sum(hold)),hold_rest_threshold_exceed_frames=geom_error,
                max_settled_physical_dq_rad_s=float(np.abs(ph["v"][hold]).max()) if np.any(hold) else None,
                signed_hold_material_error_m=hold_error)

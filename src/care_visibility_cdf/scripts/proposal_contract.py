"""Decode observation steering proposals. Motion must still receive native safety approval."""
import math
import os
from numbers import Integral, Real


def local_contract_enabled():
    return os.environ.get("CARE_REPLACEMENT_LOCAL_DIRECTION_CONTRACT") == "true"


def _number(value):
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def _sensor(value):
    return isinstance(value, Integral) and not isinstance(value, bool) and 0 <= value < 8


def joint_vector(value):
    if isinstance(value, (str, bytes, dict)) or not hasattr(value, "__len__"):
        return None
    try:
        if len(value) == 7 and all(_number(v) for v in value):
            return list(map(float, value))
    except (TypeError, ValueError):
        pass
    return None


def _invalid(field):
    return "contract_error", None, None, field


def classify_proposal(result):
    """Return kind, joint target, head and exact failure field/reason."""
    if not isinstance(result, dict):
        return _invalid("result")
    hybrid = result.get("per_sensor_hybrid")
    if hybrid is None:
        if not _number(result.get("final_f_min")):
            return _invalid("final_f_min")
        q = joint_vector(result.get("q_vis"))
        return ("scalar", q, None, "") if q is not None else _invalid("q_vis")
    if not isinstance(hybrid, dict):
        return _invalid("per_sensor_hybrid")
    if hybrid.get("proposal_kind") != "local_r1_direction":
        if type(hybrid.get("accepted")) is not bool:
            return _invalid("per_sensor_hybrid.accepted")
        if not hybrid["accepted"]:
            return "rejected_view", None, None, "no_accepted_view"
        sid = hybrid.get("selected_sensor_id")
        if not _sensor(sid):
            return _invalid("per_sensor_hybrid.selected_sensor_id")
        q = joint_vector(hybrid.get("selected_q_vis"))
        if q is None:
            return _invalid("per_sensor_hybrid.selected_q_vis")
        if joint_vector(result.get("q_vis")) != q:
            return _invalid("q_vis")
        return "accepted_view", q, int(sid), ""

    rows = hybrid.get("candidates")
    if not isinstance(rows, (list, tuple)):
        return _invalid("per_sensor_hybrid.candidates")
    if not rows:
        return "no_direction", None, None, "no_candidates"
    sid = result.get("per_sensor_selected_sensor_id")
    if not _sensor(sid):
        return _invalid("per_sensor_selected_sensor_id")
    if not _sensor(hybrid.get("selected_sensor_id")) or hybrid["selected_sensor_id"] != sid:
        return _invalid("per_sensor_hybrid.selected_sensor_id")
    q = joint_vector(result.get("q_vis"))
    if q is None:
        return _invalid("q_vis")
    match = None
    any_gain = False
    for i, row in enumerate(rows):
        prefix = "per_sensor_hybrid.candidates[" + str(i) + "]"
        if not isinstance(row, dict):
            return _invalid(prefix)
        if not _sensor(row.get("sensor_id")):
            return _invalid(prefix + ".sensor_id")
        candidate = joint_vector(row.get("q"))
        if candidate is None:
            return _invalid(prefix + ".q")
        for key in ("start_margin_m", "target_margin_m"):
            if not _number(row.get(key)):
                return _invalid(prefix + "." + key)
        any_gain |= row["target_margin_m"] > row["start_margin_m"]
        if row["sensor_id"] == sid and candidate == q:
            if match is not None:
                return _invalid(prefix + ".ambiguous_selected_q")
            match = row
    if match is None:
        return _invalid("per_sensor_hybrid.candidates.selected_q")
    if not any_gain:
        return "direction_no_progress", q, int(sid), "no_margin_improvement"
    if match["target_margin_m"] <= match["start_margin_m"]:
        return "rejected_direction", q, int(sid), "selected_direction_no_progress"
    return "local_r1_direction", q, int(sid), ""


def replacement_target(result):
    """Read publication metadata from the same branch as the chosen head and q."""
    kind, q, sensor, why = classify_proposal(result)
    if kind not in ("local_r1_direction", "accepted_view"):
        if kind == "scalar":
            return None, "contract_error", "per_sensor_hybrid"
        if kind in ("rejected_view", "rejected_direction"):
            return None, "geometry_rejected:" + why, why
        return None, kind, why
    local = kind == "local_r1_direction"
    info = result if local else result["per_sensor_hybrid"]
    prefix = "per_sensor_selected_" if local else "selected_"
    mask_field = "q_vis_joint_mask" if local else "selected_joint_mask"
    mask = joint_vector(info.get(mask_field))
    if mask is None:
        return None, "contract_error", mask_field
    frame = info.get(prefix + "sensor_frame")
    rank = info.get(prefix + "rank")
    if not isinstance(frame, str) or not frame:
        return None, "contract_error", prefix + "sensor_frame"
    if not isinstance(rank, Integral) or isinstance(rank, bool) or rank < 1:
        return None, "contract_error", prefix + "rank"
    initial = joint_vector(result.get("q_zero"))
    if initial is None:
        return None, "contract_error", "q_zero"
    return dict(kind=kind, q=q, sensor=sensor, frame=frame, rank=int(rank),
                mask=mask, seed=initial), "joint_candidate_built", ""


def local_step_geometry(runtime, points, target, minimum_g):
    """Use fresh conservative G on the same points for both poses and retain LOS checks."""
    q, sid = target["q"], target["sensor"]
    g = dict(runtime._candidate_geometry(points, q, sid, minimum_conservative_g=minimum_g))
    if target["kind"] != "local_r1_direction":
        return g
    start = runtime._fov_objective(points, target["seed"], sid)
    end = g["min_conservative_g"]
    reason = g["reject_reason"]
    if not _number(start) or not _number(end) or not _number(g["min_nominal_margin"]):
        reason = "nonfinite_margin"
    elif end <= start:
        reason = "selected_direction_no_progress"
    elif not g["conservative_passes"]:
        reason = "conservative_fov"
    elif g["any_primitive_self_occluded"]:
        reason = "primitive_self_occlusion"
    elif reason == "external_occupied_occlusion" or (g["external_occlusion"] or {}).get("blocked"):
        reason = "external_occupied_occlusion"
    elif reason in ("nominal_fov", "accepted"):
        reason = "accepted"
    g.update(accepted=reason == "accepted", reject_reason=reason,
             direction_start_margin_m=float(start), direction_target_margin_m=float(end))
    return g


def publication_fields(target):
    return dict(selected_q_vis=target["q"], selected_joint_mask=target["mask"],
                selected_sensor_frame=target["frame"], selected_rank=target["rank"],
                selected_sensor_id=target["sensor"])

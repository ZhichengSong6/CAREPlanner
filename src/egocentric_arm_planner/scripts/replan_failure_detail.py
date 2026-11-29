"""Evidence for a negative online verification decision. Does not decide a gate."""
import math


def _age(value):
    try:
        age = float(value)
        return age if math.isfinite(age) else None
    except (TypeError, ValueError):
        return None


def failure_detail(gate, diag, source):
    kind = diag.get("failure_kind", "none")
    wrist = diag.get("wrist_evidence") or {}
    reason = wrist.get("reason")
    if reason in ("measured_state_stale", "snapshot_stale"):
        measured = reason == "measured_state_stale"
        part = "joint_state" if measured else "wrist_snapshot"
        age = _age(wrist.get("measured_age_s" if measured else "snapshot_age_s"))
        if age is None:
            return part + "_age_unavailable"
        return part + ("_future" if age < 0 else "_too_old")
    if reason in ("snapshot_service_error", "snapshot_invalid", "measured_state_missing_joint"):
        return {"snapshot_service_error": "wrist_snapshot_service_error",
                "snapshot_invalid": "wrist_snapshot_invalid",
                "measured_state_missing_joint": "joint_state_missing_joint"}[reason]
    if kind == "unified_state_evidence_unavailable":
        return diag.get("native_state_subcondition") or kind
    if gate == "start_continuity":
        return "tracker_stopping_before_commit" if source == "tracker_stopping_before_commit" else "commit_start_measured_mismatch"
    if kind not in ("", "none", None):
        return kind
    return diag.get("vbc_protocol_reason") if diag.get("vbc_protocol_reason") not in (None, "", "none") else source or gate

"""Exact single-group interventions; never inherit the invalid combined P rollback."""
from round15_bisect import GROUPS


def flags(row):
    values=dict(row['matched_baseline_flags'])
    group=row['intervention']
    if group in ('delta','zeta'):
        values.update({key:'false' for key in GROUPS[group]})
    elif group not in ('R','F'):
        raise ValueError('Unregistered Round16 intervention')
    values.update(CARE_DIAGNOSTIC_RUN='true',CARE_TRACKING_GRID_DIAGNOSTICS='true',
                  CARE_ROUND15_DIAGNOSTICS='true',CARE_MONITOR_PREDICTION_FIX='false',
                  CARE_IMMUTABLE_MAP_SNAPSHOT='false',CARE_NAMED_FAILURE_TERMINAL='false',
                  CARE_REQUEST_TRANSPORT_FIX='false')
    if group=='F':
        values.update(CARE_REQUEST_TRANSPORT_FIX='true',CARE_REQUEST_INVARIANT_RECOVERY='true',
                      CARE_REQUEST_INVARIANT='true',CARE_NAMED_FAILURE_TERMINAL='true',CARE_IMMUTABLE_MAP_SNAPSHOT='true',
                      CARE_SOURCE_CLOCK_BARRIER='true',CARE_WRIST_AUDIT_SPARSE='true',
                      CARE_PLAN_PHASE_TRACE='true',CARE_CONSTRAINT_MULTIPLIERS='true')
    return values


def install(runtime,row,controls):
    if not row.get('diagnostic') or row.get('physics_rate_hz'):
        raise ValueError('Round16 task windows are diagnostic and naturally paced')
    controls['environment'].update(flags(row))
    if row.get('host_probe'):
        controls['environment'].update(CARE_DIAGNOSTIC_HOST_PROBE='true',
            CARE_DIAGNOSTIC_AFFINITY=row.get('affinity_variant','a'),CARE_MAP_PIPELINE_DIAGNOSTICS='true')

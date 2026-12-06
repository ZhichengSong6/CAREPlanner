"""Passive native FOV/LOS receipts. No new visibility computation or selection."""
import itertools
import json
import os
from pathlib import Path
import threading
import time

_lock = threading.Lock()
_counter = itertools.count(1)
_stream = None

def enabled():
    return os.environ.get('CARE_VISCDF_AUDIT_LOG', 'false') == 'true'

def record_filter(result, points, q, sensor, fov_pass, los_pass, contract=None):
    if not enabled():
        return
    from viscdf_query_audit import QueryAudit
    global _stream
    with _lock:
        if _stream is None:
            folder = Path(os.environ['CARE_VISCDF_AUDIT_DIR'])
            folder.mkdir(parents=True, exist_ok=True)
            _stream = (folder / ('filters_%d.jsonl' % os.getpid())).open('x', buffering=1)
        receipt = dict(schema=1, pid=os.getpid(), sequence=next(_counter),
            ros_ns=QueryAudit.stamp(), monotonic_ns=time.monotonic_ns(),
            sensor_id=int(sensor), q=q.tolist(), points=points.tolist(),
            fov_pass=bool(fov_pass), los_pass=bool(los_pass),
            final_pass=bool(result['accepted']),
            conservative_pass=bool(result['conservative_passes']),
            reason=result['reject_reason'])
        if contract is not None:receipt['contract']=contract
        # Keep the exact decision receipt; no later nearest-time inference.
        _stream.write(json.dumps(receipt, separators=(',', ':'), allow_nan=False)+'\n')
        result['audit_filter_receipt'] = receipt

def carry_selected(obligation, hybrid):
    if enabled():
        obligation['audit_filter_receipt'] = hybrid.get('selected_filter_receipt')

def carry_geometry(obligation, geometry):
    if enabled():
        obligation['audit_filter_receipt'] = geometry.get('audit_filter_receipt')

def binding(receipt, q, points, sensor, mask):
    """Validate carried native identity, allowing only sensor-independent joints."""
    import numpy as np
    if not isinstance(receipt, dict):
        return dict(valid=False, reason='missing_native_filter_receipt')
    active = np.ones(7, bool) if mask is None else np.asarray(mask) > .5
    rq, rp = np.asarray(receipt['q']), np.asarray(receipt['points'])
    valid = (receipt['sensor_id'] == int(sensor) and rq.shape == (7,)
        and np.array_equal(rq[active], np.asarray(q)[active])
        and rp.shape == np.asarray(points).shape and np.array_equal(rp, np.asarray(points))
        and all(type(receipt.get(k)) is bool for k in ('fov_pass', 'los_pass', 'final_pass')))
    return dict(valid=bool(valid), reason='exact_native_receipt' if valid else 'native_filter_target_mismatch',
        pid=receipt['pid'], sequence=receipt['sequence'])

def hybrid_receipt(hybrid, sensor, q):
    """Mirror the native candidate pool's declared first-per-sensor order."""
    if not enabled():return None
    import numpy as np
    choices=[(hybrid.get('selected_sensor_id'),hybrid.get('selected_q_vis'),hybrid.get('selected_filter_receipt'))]
    choices += [(r.get('selected_sensor_id'),r.get('selected_q_vis'),r.get('selected_filter_receipt'))
                for r in hybrid.get('native_alternatives',[]) if r.get('accepted')]
    choices += [(r.get('sensor_id'),r.get('q_candidate'),r.get('geometry',{}).get('audit_filter_receipt'))
                for r in hybrid.get('attempts',[]) if r.get('geometry',{}).get('accepted')]
    for sid,pose,receipt in choices:
        if sid==sensor:
            return receipt if np.array_equal(np.asarray(pose),np.asarray(q)) else None
    return None

def carry_shared(first, shared, region_id):
    if not enabled():return
    proposed=shared.get('audit_filter_receipts_by_region',{}).get(str(region_id))
    args=(first['q_vis'],first['points'],first.get('per_sensor_selected_sensor_id',-1),first.get('q_vis_joint_mask'))
    if binding(proposed,*args)['valid']:first['audit_filter_receipt']=proposed
    elif not binding(first.get('audit_filter_receipt'),*args)['valid']:first['audit_filter_receipt']=None

"""Passive proposal provenance. The proposal is never modified or republished."""
import json
import os


def record(generator, message, route, logger=None):
    if os.getenv('CARE_TASK_ATTEMPT_TRACE') != 'true':
        return False
    try:
        if logger is None:
            import rospy
            logger = rospy.loginfo
        def number(key):
            value = route.get(key)
            return None if value is None else float(value)
        payload = dict(generator_module=type(generator).__module__,
            generator_class=type(generator).__qualname__, proposal_ns=message.header.stamp.to_nsec(),
            frame=message.header.frame_id, cost=number('cost'), direct_cost=number('direct_cost'),
            identity=str(route.get('identity', 'unavailable')),
            points=[list(p.positions) for p in message.points],
            selection_rule='existing_generator_publish_ready; no selection intervention')
        logger('[TA_PROPOSAL] ' + json.dumps(payload, separators=(',', ':'), allow_nan=False))
        return True
    except Exception:
        # A diagnostic serialization failure must not affect any proposal or
        # robot control decision. Missing trace coverage is a failed audit.
        return False

"""Opt-in return-point records for route calls, without modifying their results."""
from functools import wraps
import os
import threading
import time

import rospy

_local = threading.local()


def route_empty(owner, reason, result=None):
    stack = getattr(_local, 'stack', ())
    if stack:
        stack[-1]['reason'] = reason
    return result


def route_call(function):
    @wraps(function)
    def call(owner, *args, **kwargs):
        if os.getenv('CARE_ROUTE_DIAGNOSTICS') != 'true':
            return function(owner, *args, **kwargs)
        if not hasattr(_local, 'stack'):
            _local.stack = []
        event = dict(generator=function.__module__, method=function.__name__, reason='returned')
        _local.stack.append(event)
        start = time.monotonic_ns()
        try:
            return function(owner, *args, **kwargs)
        except Exception:
            event['reason'] = 'exception'
            raise
        finally:
            _local.stack.pop()
            # A recording failure must never change the route result or exception.
            try:
                event.update(ros_ns=rospy.Time.now().to_nsec(), wall_ns=time.time_ns(),
                             elapsed_wall_ns=time.monotonic_ns()-start)
                owner.node._trace_observation('route_call_result', **event)
            except Exception:
                pass
    return call

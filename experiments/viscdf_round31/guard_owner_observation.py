"""Preserve the first native guard failure value before cleanup overwrites it."""
def instrument(source):
    anchor="                        result['guard_failure']='Guard died or heartbeat became stale'\n"
    if source.count(anchor)!=1:raise RuntimeError('Unknown native guard failure boundary')
    return source.replace(anchor,anchor+
        "                        result['guard_failure_first_snapshot']=dict(owner_monotonic_s=now, owner_wall_ns=time.time_ns(), guard=dict(guard))\n")


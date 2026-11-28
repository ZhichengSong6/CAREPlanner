"""Split the observed grant interval into measured lock acquires and other covered time."""

import argparse
import json
from pathlib import Path


def union(spans):
    total = 0.0
    last = float("-inf")
    for start, end in sorted(spans):
        total += max(0.0, end - max(start, last))
        last = max(last, end)
    return total


def breakdown(event):
    stop = event["first_mono_s"]
    start = stop - event["receiver_to_first_s"]
    lock_wait = event["lock_wait_s"]
    details = event.get("actual_lock_acquisitions")
    base = dict(
        request_id=event["request_id"],
        native_to_first_ms=1000 * event["native_to_first_s"],
        reported_lock_wait_ms=1000 * lock_wait,
        has_separate_acquire_trace=details is not None,
    )
    if details is None:
        return base, []
    intervals = {}
    rows = []
    for detail in details:
        lo, hi = max(start, detail["start"]), min(stop, detail["end"])
        if hi <= lo:
            continue
        lock = detail["lock"]
        if detail["acquired"]:
            intervals.setdefault(lock, []).append((lo, hi))
        rows.append(
            dict(
                request_id=event["request_id"],
                lock=lock,
                acquired=detail["acquired"],
                call_ms=(hi - lo) * 1000,
                holder_stack=" > ".join(detail["holder"]),
            )
        )
    total = union([span for group in intervals.values() for span in group])
    base.update(
        blocking_owner_acquire_ms=1000 * union(intervals.get("replacement", [])),
        blocking_seed_acquire_ms=1000 * union(intervals.get("seed_gate", [])),
        blocking_acquire_union_ms=1000 * total,
        remaining_reported_wait_ms=max(0.0, 1000 * (lock_wait - total)),
    )
    return base, rows


def score(root):
    from summarize_replacement_funnel import write_table

    grants, acquires = [], []
    for path in sorted((root / "native").glob("c613[ms]*.json")):
        native = json.loads(path.read_text())["grant"]
        tag = path.stem
        funnel = root / "funnel" / path.name
        direction_rows = json.loads(funnel.read_text()) if funnel.is_file() else {}
        operations = {
            r["request_id"]: "replace" for r in direction_rows.get("requests", [])
        }
        operations.update(
            {
                i: "owner_promotion"
                for i in direction_rows.get("native_owner_promotions_excluded", [])
            }
        )
        for event in native["rows"]:
            base, observed = breakdown(event)
            operation = operations.get(event["request_id"], "unresolved")
            grants.append(dict(tag=tag, operation=operation, **base))
            acquires.extend(
                dict(tag=tag, operation=operation, **detail) for detail in observed
            )
        for missed in native["missing"]:
            grants.append(
                dict(
                    tag=tag,
                    request_id=missed,
                    operation=operations.get(missed, "unresolved"),
                    has_separate_acquire_trace=False,
                    unprocessed_or_missing_receipt=True,
                )
            )
    write_table(root / "c5_lock_grants.csv", grants)
    path = root / "c5_lock_acquires.csv"
    if acquires:
        write_table(path, acquires)
    else:
        temp = path.with_suffix(".writing")
        temp.write_text("tag,operation,request_id,lock,acquired,call_ms,holder_stack\n")
        temp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("round_dir", type=Path)
    score(parser.parse_args().round_dir)

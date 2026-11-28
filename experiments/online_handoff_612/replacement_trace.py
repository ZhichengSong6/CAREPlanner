"""Read the lazy replacement JSONL or prove that no request was made in the recorded run."""
import json

MEMBER="run/projector_traces/candidate_replacement.jsonl"

def records(archive):
    if MEMBER in archive.namelist():
        with archive.open(MEMBER) as stream:
            return [json.loads(line) for line in stream if line.strip()]
    for kind in ("trigger","request","grant"):
        with archive.open("run/candidate_replacement_"+kind+".csv") as stream:
            if any(row[:1].isdigit() for row in stream):
                raise ValueError("Replacement trace missing despite a native "+kind)
    samples=0
    with archive.open("run/local_planner_summary.csv") as stream:
        for line in stream:
            if not line[:1].isdigit():continue
            fields=dict(x.split(b"=",1) for x in line.split() if b"=" in x)
            if not all(fields.get(k)==b"0" for k in (b"candidate_replacement_trigger_count",
                        b"candidate_replacement_pending",b"candidate_replacement_trigger_pending")):
                raise ValueError("Cannot prove empty replacement history")
            samples+=1
    if not samples:raise ValueError("Missing native scheduler history")
    return []

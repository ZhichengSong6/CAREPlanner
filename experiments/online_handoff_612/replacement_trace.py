"""Read the lazy replacement JSONL or prove that no request was made in the recorded run."""
import json,os,csv,io

MEMBER="run/projector_traces/candidate_replacement.jsonl"

def records(archive):
    if MEMBER in archive.namelist():
        with archive.open(MEMBER) as stream:
            return [json.loads(line) for line in stream if line.strip()]
    if os.getenv('CARE_DIAGNOSTIC_UNHANDLED_REPLACEMENT_INPUTS')=='true':
        tables={kind:list(csv.DictReader(io.TextIOWrapper(archive.open('run/candidate_replacement_'+kind+'.csv'))))
                for kind in ('trigger','request','grant')}
        # An observed trigger is not proof that its receiving runtime processed
        # it. Preserve that missing receipt explicitly; never fabricate grants,
        # requests, or the receiver's private state transitions.
        if tables['trigger'] and not tables['request'] and not tables['grant']:
            from round11_dual_clock import ClockPairs
            clock=ClockPairs.load(os.environ['CARE_DIAGNOSTIC_CLOCK_PAIRS_FILE'])
            result=[];excluded=[];window=None
            if os.environ.get('CARE_ROUND18_CENSOR_OUTSIDE_TASK_DIAGNOSTICS')=='true':
                from pathlib import Path
                window=json.loads(Path(os.environ['CARE_DIAGNOSTIC_CLOCK_PAIRS_FILE']).with_name('task_clock.json').read_text())
                lo=window['arm_clock_ns'];hi=lo+round(window['target_sim_duration_s']*1e9)
            for row in tables['trigger']:
                stamp=int(row['%time'])
                if window and not lo<=stamp<=hi:
                    excluded.append(dict(receipt_ros_ns=stamp,native_csv=row,reason='Outside exact declared task interval; retained, not assigned an invented wall timestamp'))
                    continue
                wall,_=clock.wall_ns(stamp)
                values=dict(x.split('=',1) for x in row['field.data'].split() if '=' in x)
                result.append(dict(event='unhandled_native_trigger',ros_s=stamp/1e9,monotonic_s=wall/1e9,
                    trigger_reason=values.get('reason'),native_input=values,runtime_receipt_missing=True,
                    source='Native trigger CSV, no runtime JSONL; wall clock interpolated from paired receipts'))
            if window:
                from pathlib import Path
                p=Path(os.environ['CARE_ROUND18_OUTSIDE_TASK_DIAGNOSTICS_FILE']);p.parent.mkdir(parents=True,exist_ok=True)
                p.write_text(json.dumps(dict(interval_ros_ns=[lo,hi],excluded=excluded,raw_archive_unchanged=True),indent=2)+'\n')
            return result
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

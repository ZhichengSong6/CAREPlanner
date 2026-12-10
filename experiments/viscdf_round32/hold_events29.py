"""Actual named native hold versus waiting events, from retained original CSV."""
import collections,csv,io,re,zipfile
from round26_common import *

def run():
    rows=[];counts=collections.Counter()
    for p in sorted((OUT/'paper_windows/round29').glob('*.zip')):
        with zipfile.ZipFile(p)as z:
            result=json.loads(z.read('window/result.json'))
            if result['reached']:continue
            lo=result['clock']['arm_clock_ns'];hi=result['clock']['cutoff_ros_ns'];last_hold=None;last_wait=None;events=collections.Counter()
            raw=z.read('native/local_planner_summary.csv')
            for r in csv.DictReader(io.StringIO(raw.decode())):
                stamp=int(r['%time'])
                if not lo<=stamp<=hi:continue
                fields=dict(re.findall(r'([A-Za-z0-9_]+)=([^\s]+)',','.join([r.get('field.data','')]+r.get(None,[]))));event=fields.get('event','missing');events[event]+=1
                value=dict(time_s=(stamp-lo)*1e-9,event=event,fields=fields)
                if'hold'in event:last_hold=value
                if'waiting'in event:last_wait=value
            cause=OUT/'failure_causes'/(p.stem+'.json');primary=json.loads(cause.read_text())['primary']if cause.exists()else None
            if primary=='no_progress':counts[(last_hold or{}).get('event','no_explicit_named_hold')]+=1
            rows.append(dict(tag=p.stem,scene=result.get('generated_scene_index'),stack=json.loads(z.read('window/record_qualification.json'))['mode'],primary=primary,last_named_hold=last_hold,last_waiting_event=last_wait,native_event_counts=dict(events),source_native_csv_sha256=hashlib.sha256(raw).hexdigest(),scope='Exact native event names; waiting events are not relabeled as holds. Tracker hold commands are separate producer records.'))
    value=dict(rows=rows,no_progress_last_named_hold_counts=dict(counts));save(OUT/'P1/hold_event_summary.json',value);print('HOLD_EVENT_SUMMARY',len(rows),dict(counts),flush=True);return value
if __name__=='__main__':run()

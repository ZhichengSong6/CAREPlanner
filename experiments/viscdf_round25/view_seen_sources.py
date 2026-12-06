"""Trace the fixed35 legacy selected-target hits with honest clock/head bounds."""
import csv,gzip,re
from collections import Counter
import numpy as np
from round25_common import *

PHYSICS=np.dtype([('ns','<i8'),('state','<f8',28),('contacts','<u4')])

def fields(row):
    text=','.join([row.get('field.data','')]+row.get(None,[]))
    return dict(re.findall(r'(?:^|\s)([A-Za-z0-9_]+)=([^\s]+)',text))

def run():
    fixed=R24/'VA/selected_then_seen.json';source=json.loads(fixed.read_text());hits=[r for r in source['rows']if r['any_certain']]
    if len(hits)!=35 or any(r['any_certain']!=r['any_possible']for r in source['rows']):raise RuntimeError('Fixed35 hit dataset changed')
    rows=[];inputs=[]
    for tag in sorted({r['tag']for r in hits}):
        folder=R23/'windows'/tag;data=json.loads((R23/'VisCDF_online'/tag/'D4.json').read_text())['rows']
        writesfile=R24/'VA'/tag/'write_replay.json';events=json.loads(writesfile.read_text())['events']
        physical=folder/'physics.bin';state=np.memmap(physical,PHYSICS,mode='r');times=state['ns']
        result=json.loads((folder/'result.json').read_text());regimefile=Path(result['raw_run_directory'])/'regime_summary.csv'
        regime=[]
        with regimefile.open()as f:
            for r in csv.DictReader(f):regime.append((int(r['%time']),fields(r)))
        rt=np.asarray([r[0]for r in regime],np.int64)
        def classify(t):
            at=int(np.searchsorted(times,t))
            if at>=len(times)or int(times[at])!=t:return 'unresolved',None
            speed=float(np.max(abs(state['state'][at,21:28])))
            j=int(np.searchsorted(rt,t,side='right'))-1
            active={}if j<0 else regime[j][1]
            if speed<=.01:return 'stationary',active
            if active.get('state')=='REPAIR'and active.get('active_observation')=='1':return 'observation_pursuit',active
            if active.get('state')in('NORMAL','PROBE_NORMAL','EXECUTING'):return 'ordinary_goal',active
            return 'unresolved',active
        inputs.append(dict(tag=tag,physical_file=str(physical),physical_sha256=sha(physical),
            D4_file=str(R23/'VisCDF_online'/tag/'D4.json'),D4_sha256=sha(R23/'VisCDF_online'/tag/'D4.json'),
            write_replay_file=str(writesfile),write_replay_sha256=sha(writesfile),regime_file=str(regimefile),regime_sha256=sha(regimefile)))
        for hit in[r for r in hits if r['tag']==tag]:
            selected=data[hit['selection']-1]['selected'];begin=int(selected['ros_ns']);end=begin+3_000_000_000
            relevant=[e for e in events if e['cell']==hit['cell']and e['write_upper_ns']>=begin and e['write_lower_ns']<=end]
            guaranteed=[e for e in relevant if begin<=e['write_lower_ns']and e['write_upper_ns']<=end]
            if not guaranteed:raise RuntimeError('Certain hit has no bounded accepted write')
            first_upper=min(e['write_upper_ns']for e in guaranteed)
            candidates=[e for e in relevant if e['write_lower_ns']<=first_upper]
            lower=max(begin,min(e['write_lower_ns']for e in candidates));qgoal=np.asarray(selected['q'])
            intervals=[];classes=set();head_certain=255;head_possible=0;source_distances=[];distance_values=[]
            for event in candidates:
                t=int(event['source_ns']);phase,reg=classify(t);at=int(np.searchsorted(times,t))
                distance=None if at>=len(times)or int(times[at])!=t else float(np.linalg.norm(state['state'][at,14:21]-qgoal))
                source_distances.append(distance);head_certain&=int(event['sensors_certain']);head_possible|=int(event['sensors_possible'])
                lo=max(begin,int(event['write_lower_ns']));hi=min(first_upper,int(event['write_upper_ns']))
                sample=np.arange(((lo+999999)//1000000)*1000000,hi+1,1000000,dtype=np.int64)
                phases={classify(int(ti))[0]for ti in sample};classes.update(phases)
                ix=np.searchsorted(times,sample);valid=(ix<len(times));ix=ix[valid];sample=sample[valid]
                ix=ix[times[ix]==sample]
                if len(ix):distance_values.extend(np.linalg.norm(state['state'][ix,14:21]-qgoal,axis=1).tolist())
                intervals.append(dict(source_ns=t,write_interval_ns=[event['write_lower_ns'],event['write_upper_ns']],
                    source_motion_class=phase,source_q_distance_rad=distance,
                    source_regime=reg,write_interval_classes=sorted(phases),
                    sensor_certain_bits=event['sensors_certain'],sensor_possible_bits=event['sensors_possible'],head_attribution_qualified=event['head_attribution_qualified']))
            source_classes={e['source_motion_class']for e in intervals}
            source_distance=[v for v in source_distances if v is not None]
            rows.append(dict(tag=tag,selection=hit['selection'],point=hit['point'],cell=hit['cell'],
                selected_sensor=hit['sensor'],first_write_interval_ns=[lower,first_upper],
                classification=next(iter(source_classes))if len(source_classes)==1 and'unresolved'not in source_classes else'interval_ambiguous',
                write_interval_classification=next(iter(classes))if len(classes)==1 and'unresolved'not in classes else'interval_ambiguous',
                acquisition_motion_classes=sorted(source_classes),
                q_distance_at_acquisition_rad_interval=None if not source_distance else[min(source_distance),max(source_distance)],
                possible_motion_classes=sorted(classes),
                sensors_certain=[i for i in range(8)if head_certain&(1<<i)],sensors_possible=[i for i in range(8)if head_possible&(1<<i)],
                selected_q_distance_rad_interval=None if not distance_values else[min(distance_values),max(distance_values)],
                possible_first_writes=intervals))
        del state
    save(OUT/'VQ2/input_packet.json',dict(fixed_hits=35,selection_instances=35,unique_cells=len({(r['tag'],r['cell'])for r in hits}),
        source_sha256=sha(fixed),inputs=inputs,C2_is_not_part_of_fixed35=True,
        C2_retirement_does_not_remove_these_protected_R23_inputs=True))
    summary=dict(rows=rows,classification_counts=dict(Counter(r['classification']for r in rows)),
        source_sha256=sha(fixed),input_packet_sha256=sha(OUT/'VQ2/input_packet.json'),
        scope='Fixed35 selection-target instances. Primary category uses the qualified acquisition-source timestamp; native actual-write clocks remain bounded intervals with their own category. Unknown heads stay possible0–7 when old full-grid reconciliation failed. Motion purpose is recorded F0 mode plus actual1ms speed, not an identified causal contribution from VisCDF. PROBE_NORMAL is a normal-task prefix; observation pursuit may concern a newer target.',
        stationary_threshold_rad_s=.01,unresolved_intervals_explicit=True,
        distance='Full7-joint Euclidean distance to the originally selected pose over possible first-write intervals. No nearest-map or temporal interpolation substitution.')
    save(OUT/'VQ2/results.json',summary);print('VQ2',len(rows),summary['classification_counts'],flush=True)

if __name__=='__main__':
    with allocation('Round25 fixed35 legacy first-see attribution'):run()

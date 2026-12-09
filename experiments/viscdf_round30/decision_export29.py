"""Export only published frozen decision/query evidence; do not invent starts."""
import argparse,csv,gzip
from collections import Counter
import numpy as np
from round26_common import *

def run(tag):
    folder=OUT/'windows'/tag;clock=json.loads((OUT/'windows/timing'/tag/'task_clock.json').read_text());lo=clock['arm_clock_ns'];hi=clock.get('cutoff_ros_ns',lo+60_000_000_000)
    queries=[];selected=[]
    for p in sorted((folder/'viscdf_audit').glob('queries_*.jsonl')):
        for line in p.open():
            r=json.loads(line)
            if r.get('ros_ns')is not None and lo<=r['ros_ns']<=hi and r.get('source','viscdf')=='viscdf'and r.get('role')!='selected_pose_measurement':queries.append(r)
    for p in sorted((folder/'viscdf_audit').glob('selected_*.jsonl')):
        selected += [r for r in map(json.loads,p.read_text().splitlines())if r.get('ros_ns')is not None and lo<=r['ros_ns']<=hi]
    selected.sort(key=lambda r:r['ros_ns']);batch=Counter(len(r['inputs_p_then_q'])for r in queries)
    # D3 is the actual query input, not a reconstruction of candidate sets.
    snapshot=OUT/'decision_audit'/tag;snapshot.mkdir(parents=True,exist_ok=True)
    payload=dict(tag=tag,queries=queries,selected=selected,map_receipt_join=json.loads((folder/'map_receipt_join.json').read_text())if(folder/'map_receipt_join.json').exists()else None)
    target=snapshot/'published_decision_payloads.json.gz'
    with gzip.GzipFile(str(target),'wb',mtime=0)as f:f.write(json.dumps(payload,separators=(',',':')).encode())
    if target.stat().st_size>50000000:raise RuntimeError('Decision audit attachment exceeds50MB; retain original and report, never truncate')
    consumed_maps=None
    if (folder/'map_receipt_join.json').exists() and (folder/'float_map.index.jsonl').exists():
        from snapshot_decoder import backing,blob
        from map_codec29 import encode
        container,index=backing(folder/'float_map')
        available={r['sha256']:r for r in map(json.loads,Path(index).read_text().splitlines())}
        planning_receipts=[r for r in payload['map_receipt_join']['rows']if not r['receipt']['node'].startswith('/execution_vbc_audit/')]
        wanted={r['snapshot_sha256']for r in planning_receipts}
        source_rows=sorted((available[h]for h in wanted),key=lambda r:r['offset'])
        packed=snapshot/'consumed_float_maps.sblocks'
        retained=encode(source_rows,container,packed)
        old_index=snapshot/'consumed_float_maps.index.json'
        if old_index.exists()and not(snapshot/'pre_shuffle_index.json').exists():
            __import__('shutil').copy2(old_index,snapshot/'pre_shuffle_index.json')
        save(old_index,dict(rows=retained,all_payload_sha256_verified=True,source_container_sha256=sha(container),encoding='R29MAPSHUFFLE1; byte-plane135 permutation; XOR previous frame; zlib6; keyframe16',decoder_source_sha256=sha(Path(__file__).with_name('map_codec29.py'))))
        consumed_maps=dict(file=str(packed),sha256=sha(packed),index=str(old_index),frames=len(retained),scope='Exact full floating-point snapshots consumed by planning-side candidate verification clients; execution-only monitor maps are outside the selection-input audit. Every retained raw byte verified after decoding. A VisCDF query without a published map-version binding remains explicitly unbound; no nearest-map substitution.')
        old=snapshot/'consumed_float_maps.dblocks'
        if old.exists():
            save(snapshot/'encoding_conversion.json',dict(old_file=str(old),old_sha256=sha(old),old_bytes=old.stat().st_size,new_file=str(packed),new_sha256=sha(packed),new_bytes=packed.stat().st_size,all_original_payload_bytes_verified=True,only_new_Round29_encoding_replaced=True))
            old.unlink()
    native_timings=[]
    prepared=json.loads((folder/'prepared.json').read_text());runtime=Path(prepared['folder'])/'baseline/fixed/runtime'
    for trace in runtime.glob('outputs/**/projector_traces/*.json'):
        try:
            r=json.loads(trace.read_text())
            if isinstance(r,dict)and isinstance(r.get('generation_compute_ms'),(float,int)):
                native_timings.append(dict(file=str(trace),sha256=sha(trace),ms=r['generation_compute_ms'],scope='Frozen _generate_active_set_waypoint perf_counter interval; native diagnostic file, not a published request/result pair'))
        except(ValueError,OSError):pass
    result=dict(consumed_maps=consumed_maps,native_generation_timers=native_timings,tag=tag,wall_ns=time.time_ns(),selections=len(selected),actual_neural_queries=len(queries),actual_query_pairs=sum(k*v for k,v in batch.items()),batch_size_distribution={str(k):v for k,v in sorted(batch.items())},
      selected_target_counts=[len(r.get('points',[]))for r in selected],
      request_to_result_wall_time='Unavailable: frozen selection publication does not publish a search-request identity/start timestamp. Query model_ns is not whole-search time.',
      full_candidate_set='Unavailable unless explicitly published; selected pose and actual evaluated D3 inputs retained, never inferred as the complete candidate pool.',
      map_consumed='Exact native server instance/revision and query receipt retained in map_receipt_join; no later-map substitution.',
      q_and_target_inputs='Exact D3 inputs_p_then_q',
      snapshot_file=str(target),snapshot_sha256=sha(target),snapshot_bytes=sum(p.stat().st_size for p in snapshot.iterdir()if p.is_file()),
      missing_fields_explicit=True,measurement_scope='Frozen emitted evidence only; missing whole-search timing remains unavailable rather than replaced by summing inference times.')
    save(folder/'decision_export.json',result);print('DECISION_EXPORT',tag,len(queries),'queries',len(selected),'selections',flush=True);return result
if __name__=='__main__':run(__import__('sys').argv[1])

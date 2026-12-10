"""Non-gating exact request/result and map provenance export for F2 windows."""
import argparse,collections,json,math,re
import numpy as np
from common31 import *

def records(path):
    return [json.loads(line)for line in Path(path).open()if line.strip()]

def publisher_key(row):
    return (row.get('topic'),str(row.get('trajectory_stamp_ns')),int(row.get('bundle_seq',0)),row.get('message_sha256'))

def request_key(origin):
    identity=origin.get('identity')or{}
    return (origin.get('topic'),str(identity.get('trajectory_stamp_ns')),int(identity.get('bundle_seq',0)),origin.get('message_sha256'))

def unique_publisher(origin,publishers):
    if not origin or not origin.get('identity') or not origin.get('message_sha256'):return None
    matches=publishers.get(request_key(origin),[])
    return matches[0]if len(matches)==1 else None

def unique_map_snapshots(record,queries,versions):
    matching=[]
    for q in queries:
        v=versions.get(q['snapshot_key'])
        if (v and v['instance']==record.get('instance')and int(v['revision'])==record.get('revision')and
                int(q['wall_ns'])<=int(record['received_wall_ns'])):
            matching.append(dict(snapshot_key=q['snapshot_key'],snapshot_sha256=v['sha256'],instance=v['instance'],revision=v['revision']))
    return {m['snapshot_key']:m for m in matching}

def quantiles(values):
    a=np.asarray(values,dtype=float)
    return dict(n=len(a),p50_ms=None if not len(a)else float(np.percentile(a,50)),p99_ms=None if not len(a)else float(np.percentile(a,99)),max_ms=None if not len(a)else float(np.max(a)))

def export(tag):
    folder=OUT/'windows'/tag
    logs=[r for p in(folder/'viscdf_audit').glob('f2_decisions_*.jsonl')for r in records(p)]
    native=[r for p in(folder/'f2_escape_audit').glob('*.jsonl')for r in records(p)]
    pub=collections.defaultdict(list)
    for r in native:
        if r.get('event')=='observation_request_published':pub[publisher_key(r)].append(r)
    starts={r['search_id']:r for r in logs if r.get('kind')=='selection_search_started'}
    done=[r for r in logs if r.get('kind')in('selection_result','selection_failure')]
    retained=folder/'f2_escape_audit/region_map_join_source.json'
    if (folder/'float_map.versions.jsonl').exists()and(folder/'float_map.queries.jsonl').exists():
        raw_versions=records(folder/'float_map.versions.jsonl')
        raw_queries=records(folder/'float_map.queries.jsonl')
        wanted={(r['request_sha256'],r['response_sha256'])for r in logs if r.get('kind')=='region_map_query_consumed'}
        subset=[q for q in raw_queries if(q['request_sha256'],q['response_sha256'])in wanted]
        keys={q['snapshot_key']for q in subset}
        source=dict(queries=subset,versions=[v for v in raw_versions if v['snapshot_key']in keys],
            query_source_sha256=sha(folder/'float_map.queries.jsonl'),version_source_sha256=sha(folder/'float_map.versions.jsonl'),
            scope='Exact original server metadata rows selected only by recorded service hashes; retained inputs, not computed join answers')
        if retained.exists():assert json.loads(retained.read_text())==source
        else:save(retained,source)
    else:source=json.loads(retained.read_text())
    versions={r['snapshot_key']:r for r in source['versions']}
    queries=collections.defaultdict(list)
    for r in source['queries']:queries[(r['request_sha256'],r['response_sha256'])].append(r)
    map_rows=[]
    for r in logs:
        if r.get('kind')!='region_map_query_consumed':continue
        unique=unique_map_snapshots(r,queries[(r['request_sha256'],r['response_sha256'])],versions)
        map_rows.append(dict(query_id=r['query_id'],matching_snapshots=list(unique.values()),uniquely_bound=len(unique)==1,
            request_sha256=r['request_sha256'],response_sha256=r['response_sha256']))
    maps={r['query_id']:r for r in map_rows};rows=[]
    for end in done:
        start=starts.get(end['search_id']);origin=end.get('origin');publisher=unique_publisher(origin,pub)
        full=None
        if publisher:
            delta=end['monotonic_ns']-int(publisher['monotonic_ns'])
            if delta>=0:full=delta/1e6
        source_map=end.get('map')or{}
        bound=maps.get(source_map.get('query_id'))
        rows.append(dict(search_id=end['search_id'],result_kind=end['kind'],original_request_id=(origin or{}).get('queue_request_id'),
            source_request_key=None if not origin else request_key(origin),native_publisher_matches=0 if not origin else len(pub.get(request_key(origin),[])),
            publisher_to_result_ms=full,queue_receipt_to_result_ms=None if end.get('request_to_result_ns')is None else end['request_to_result_ns']/1e6,
            search_entry_to_result_ms=end['elapsed_ns']/1e6,region_map_query_id=source_map.get('query_id'),
            consumed_region_map_uniquely_bound=bool(bound and bound['uniquely_bound']),
            actual_map_snapshots=None if bound is None else bound['matching_snapshots'],
            native_map_identity_fields=None if publisher is None else publisher.get('map_identity_fields'),
            original_queue_identity_missing=origin is None,start_record_present=start is not None))
    out=dict(tag=tag,rows=rows,searches=len(rows),native_request_bindings=sum(r['publisher_to_result_ms']is not None for r in rows),
        consumed_region_map_bindings=sum(r['consumed_region_map_uniquely_bound']for r in rows),
        full_native_request_to_result=quantiles([r['publisher_to_result_ms']for r in rows if r['publisher_to_result_ms']is not None]),
        queue_receipt_to_result=quantiles([r['queue_receipt_to_result_ms']for r in rows if r['queue_receipt_to_result_ms']is not None]),
        search_entry_to_result=quantiles([r['search_entry_to_result_ms']for r in rows]),
        map_query_bindings=map_rows,escape_events=collections.Counter(r.get('event')for r in native if r.get('event')!='observation_request_published'),
        scope='Exact topic, native bundle identity AND serialized-message SHA; missing/duplicate joins remain unbound. Region-map binding uses exact service request/response SHA plus server instance/revision. No nearest-time substitute, no new ray/model query; pure model inputs reference these audit IDs.',
        missing='Searches invoked outside original queued VBC discovery may have no primary queue origin; reported separately. A pure VisCDF query itself consumes no map.')
    save(folder/'F2_decision_metrics.json',out)
    print('F2_DECISION_METRICS',tag,len(rows),out['native_request_bindings'],out['consumed_region_map_bindings'],flush=True)
    return out

if __name__=='__main__'and '--infrastructure-check'in __import__('sys').argv:
    from infrastructure_check31 import entry
    entry('f2_metrics32',__import__('sys').argv[1:]);raise SystemExit(0)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tag');a=p.parse_args();export(a.tag)

"""Exact native evaluation -> query receipt -> saved snapshot correspondence."""
import re

def fields(text):
    return dict(re.findall(r'(?:^|\s)([A-Za-z_0-9]+)=([^\s]+)',text))

def bind(summaries,links,receipts):
    errors=[];rows=[];index={};queries={};seen=set()
    for row in links:
        key=(row['node'],row['pid'],row['evaluation'])
        if key in index:errors.append('duplicate evaluation link '+str(key))
        index[key]=row
    for row in receipts:
        r=row['receipt'];key=(r['node'],r['pid'],r['sequence'])
        if key in queries:errors.append('duplicate query receipt '+str(key))
        queries[key]=row
    for summary in summaries:
        value=summary['fields']
        try:key=(summary['node'],int(value['map_audit_pid']),int(value['map_audit_evaluation']))
        except (ValueError,KeyError):errors.append('summary missing direct native identity');continue
        if key in seen:errors.append('evaluation emitted more than one summary '+str(key));continue
        seen.add(key);link=index.get(key)
        if link is None:errors.append('missing exact evaluation link '+str(key));continue
        query=int(value['map_audit_query']);candidate=int(value['trajectory_stamp_ns'])
        if (link['query_sequence'],link['candidate_stamp_ns'])!=(query,candidate):
            errors.append('summary/link identity mismatch '+str(key));continue
        if not query:
            rows.append(dict(key=list(key),query_sequence=0,without_rpc=True,reason=value.get('reason')))
            continue
        receipt=queries.get((key[0],key[1],query))
        if receipt is None:errors.append('missing exact query '+str(key));continue
        if receipt['receipt']['candidate_stamp_ns']!=candidate:errors.append('query/candidate mismatch '+str(key));continue
        rows.append(dict(key=list(key),query_sequence=query,without_rpc=False,snapshot_key=receipt['snapshot_key'],
            snapshot_sha256=receipt['snapshot_sha256'],request_sha256=receipt['receipt']['request_sha256'],response_sha256=receipt['receipt']['response_sha256']))
    return dict(passed=not errors,errors=errors,rows=rows,ambiguous_or_unbound=len(errors),
        method='Exact node+pid+evaluation and node+pid+query keys. Candidate stamps cross-check only; no FIFO, nearest-time, or feasible-alignment choice.')

"""Replay deployed and two counterfactual samplers on identical G5 source packets."""

import argparse
import gzip
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from audit_mount_envelope import open_bag
from audit_oracle_target_rays import token_packets, RAW, FILTERED
from calibrate_tracking_envelope import save_json, sha
from h4_rays import trace, VARIANTS
from oracle_exploration import read, STUDY
from slow_motion_attribution import archive_case


def collect(root, tag, source, output):
    case, archive, _ = archive_case(root, tag)
    original = read(source/(tag+'_target_rays.json'))
    directed = read(source/(tag+'_directed.json'))
    adapter = next((case/'baseline/fixed/runtime/logs').glob('*/*/run/valid_interval_rays.jsonl'))
    if (original['archive_sha256'] != sha(archive) or original['adapter_sha256'] != sha(adapter)
            or directed['cell']['flat'] != 16937):
        raise ValueError('Missing original mapping/optical identity for ' + tag)
    records = list(map(json.loads,adapter.read_bytes().splitlines()))
    sessions = []
    with ZipFile(archive) as z, open_bag(z.read('run/geometry_observations.bag')) as bag:
        for old in original['sessions']:
            begin,end=old['begin_ns'],old['end_ns']
            pairs,sources=token_packets(bag,begin,end)
            seen=set()
            rows=[]
            for rec in records:
                stamp=rec['input_stamp_ns']
                if not begin<=stamp<=end or rec.get('status')!='published':
                    continue
                rawkey=stamp,rec['input_sha256'];fkey=stamp,rec['output_sha256']
                if rawkey not in sources or rawkey not in pairs[RAW] or fkey not in pairs[FILTERED]:
                    continue
                filtered=pairs[FILTERED][fkey]
                for head,physical in sources[rawkey].items():
                    if (head,physical) in seen or not begin<=physical<=stamp:
                        continue
                    seen.add((head,physical))
                    times=filtered['source_stamp_sec'].astype(np.int64)*10**9+filtered['source_stamp_nsec']
                    ids=np.flatnonzero((filtered['sensor_id']==head)&(times==physical))
                    a=np.column_stack([filtered['origin_'+k][ids] for k in 'xyz'])
                    b=np.column_stack([filtered[k][ids] for k in 'xyz'])
                    occupied=filtered['hit'][ids] != 0
                    for name in VARIANTS:
                        _,flags,dist=trace(a,b,occupied,name,16937)
                        for i in np.flatnonzero(flags):
                            rows.append(dict(mode=name,packet_stamp_ns=stamp,source_stamp_ns=physical,
                                             head=head,raw_sha256=rawkey[1],adapted_sha256=fkey[1],
                                             adapted_row=int(ids[i]),state_flags=int(flags[i]),first_distance_m=float(dist[i]),
                                             origin_m=a[i].tolist(),end_m=b[i].tolist(),finite_environment_hit=bool(occupied[i])))
            if len(seen)!=old['unique_physical_head_frames']:
                raise ValueError('Physical-head/packet exposure differs from preceding native audit')
            counts={}
            for mode in VARIANTS:
                group=[r for r in rows if r['mode']==mode]
                counts[mode]=dict(free_rows=sum(bool(r['state_flags']&1) for r in group),
                                  occupied_rows=sum(bool(r['state_flags']&2) for r in group),
                                  unique_fused_packets=len({(r['packet_stamp_ns'],r['adapted_sha256']) for r in group}),
                                  first_writing_packet_ns=min((r['packet_stamp_ns'] for r in group),default=None))
            if (counts['native25']['free_rows']!=old['totals'].get('free_write_rows',0)
                    or counts['native25']['occupied_rows']!=old['totals'].get('occupied_write_rows',0)):
                raise ValueError('Real 25 mm writes differ from token-matched source ledger: '+tag)
            name=tag+'_'+str(old['id'])+'_16937_writers.json.gz'
            (output/name).write_bytes(gzip.compress(json.dumps(rows,separators=(',',':')).encode(),mtime=0))
            sessions.append(dict(token=old['token'],begin_ns=begin,end_ns=end,head_frames=len(seen),
                                 raw_token_payloads=old['raw_token_payloads'],native_first_known=old['native_first_known'],
                                 raw_crossing=old['totals'].get('raw_traversal',0),
                                 missing_adapter_pairs=old['adapter_tokens_missing_archived_pair'],
                                 counts=counts,writers=name,writers_sha256=sha(output/name)))
    return dict(tag=tag,cell=16937,archive_sha256=original['archive_sha256'],adapter_sha256=sha(adapter),
                native_ledger_sha256=sha(source/(tag+'_target_rays.json')),sessions=sessions)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--workspace',type=Path,required=True)
    p.add_argument('tags',nargs='*');a=p.parse_args()
    source=a.workspace/STUDY/'612_round7/g5';out=a.workspace/STUDY/'612_round8/h4/g5_actual'
    out.mkdir(parents=True,exist_ok=True)
    for tag in a.tags or sorted(p.name.split('_target_rays.json')[0] for p in source.glob('*_target_rays.json')):
        result=collect(a.workspace,tag,source,out);save_json(out/(tag+'.json'),result)
        print(tag,[s['counts'] for s in result['sessions']],flush=True)

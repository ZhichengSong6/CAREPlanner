"""Join signed admission identities to native map-query revisions, without time guessing."""
import argparse,json,re,hashlib
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from audit_mount_envelope import open_bag
from monitor_grid_replay import GRID,states_from_grid
from slow_motion_attribution import messages
from round17_protocol import stage
from round17_records import SHADOW
from run_round8_regression import load,save


def run(root,tag):
    out=stage(root);dest=out/'retained'/tag
    rt=root/'.runtime_tmp'/tag/'baseline/fixed/runtime';archive=next(rt.glob('*live_'+tag+'.zip'))
    revisions=defaultdict(set)
    for l in (dest/'native_events.jsonl').open():
        e=json.loads(l)
        if '[TRACKING_GRID_STAGE]' in e['text']:
            f=dict(re.findall(r'(\w+)=([^ ]+)',e['text']));revisions[int(f['revision'])].add(int(f['source_ns']))
    receipts=defaultdict(list)
    for p in (root/'.runtime_tmp'/tag/'receipts').glob('map*.jsonl'):
        if 'execution_vbc' in p.name:continue
        for l in p.open():
            r=json.loads(l);receipts[int(r['trajectory_stamp_ns'])].append(r)
    joins=[];wanted=set()
    with ZipFile(archive) as z:
        for at,f in messages(z,'candidate_admission_status'):
            if f.get('admission_stage')!='terminal' or f.get('committed')!='1':continue
            owner=int(f['execution_stamp_ns']);audited=int(f.get('audited_trajectory_stamp_ns',0));stamp=int(f.get('map_stamp_ns',0))
            candidates=receipts[audited]
            row=dict(owner_ns=owner,audited_trajectory_stamp_ns=audited,admission_sequence=f['sequence'],session=f['session'],
                final_unified_map_stamp_ns=stamp,native_query_receipts=candidates)
            identities={(r['instance'],int(r['revision']),int(r['map_stamp_ns'])) for r in candidates}
            if not candidates:row['unresolved']='no exact audited-trajectory query receipt'
            else:
                query_maps=[]
                for instance,revision,query_stamp in sorted(identities):
                    if query_stamp not in revisions[revision]:
                        row['unresolved']='query revision tracking frame with exact source stamp absent';break
                    query_maps.append(dict(instance=instance,revision=revision,grid_stamp_ns=query_stamp))
                    wanted.add(query_stamp)
                row['query_maps']=query_maps
            joins.append(row)
        grids={GRID:{},SHADOW:{}}
        with open_bag(z.read('run/geometry_observations.bag')) as bag:
            for topic,msg,when in bag.read_messages(topics=[GRID,SHADOW]):
                t=msg.header.stamp.to_nsec()
                if t in wanted:
                    state=states_from_grid(msg)
                    if t in grids[topic] and not np.array_equal(grids[topic][t],state):raise ValueError('Ambiguous native grid stamp')
                    grids[topic][t]=state
    arrays={};last={};seen=set()
    for row in sorted(joins,key=lambda r:r['owner_ns']):
        if 'unresolved' in row:continue
        for entry in row['query_maps']:
            t=entry['grid_stamp_ns'];states={kind:grids[topic].get(t) for kind,topic in [('main',GRID),('strict',SHADOW)]}
            if any(v is None for v in states.values()):row['unresolved']='exact main/strict frame missing';continue
            for kind,state in states.items():
                key=kind+'_'+str(row['owner_ns'])+'_'+str(entry['revision']);previous=last.get(kind)
                ix=np.arange(len(state)) if previous is None else np.flatnonzero(previous!=state)
                arrays[key+'_indices']=ix.astype(np.int32);arrays[key+'_values']=state[ix];last[kind]=state
                entry[kind+'_tracking_states_sha256']=hashlib.sha256(state.tobytes()).hexdigest()
        row['query_response_sha256']=hashlib.sha256(json.dumps(row['native_query_receipts'],sort_keys=True,separators=(',',':')).encode()).hexdigest()
    np.savez_compressed(dest/'audit_revision_deltas.npz',**arrays)
    result=dict(tag=tag,signed=len(joins),exact_revision_joins=sum('unresolved' not in r for r in joins),joins=joins,
      scope='Actual final admission -> exact audited trajectory -> native VBC map-query receipt -> same native revision+tracking timestamp. Unified-margin check may use an earlier map than VBC and its own reported stamp is retained separately. Tracking states use published conservative tracking age semantics, not full raw floating-confidence memory. Full native query point responses are retained.',
      full_floating_confidence_snapshot=False)
    save(dest/'audit_revision_joins.json',result)
    print(tag,result['exact_revision_joins'],'/',len(joins),flush=True)
    return result

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);p.add_argument('tag');a=p.parse_args();run(a.workspace,a.tag)

"""Restore exact original observation inputs; never substitute a nearby map."""
import gzip
import numpy as np
from round25_common import *

def lines(path):
    path=Path(path)
    if not path.exists():path=Path(str(path)+'.gz')
    with(gzip.open(path,'rt')if path.suffix=='.gz'else path.open())as f:
        for line in f:
            if line.strip():yield json.loads(line)

def run():
    roots=[(R23,p.name,'F0L')for p in sorted((R23/'VisCDF_online').glob('c633l*'))]
    roots +=[(R24,p.name,'AV-A')for p in sorted((R24/'VisCDF_online').glob('c634ava*'))]
    states=[]
    for root,tag,stack in roots:
        d4=json.loads((root/'VisCDF_online'/tag/'D4.json').read_text())['rows']
        if not d4:continue
        folder=root/'windows'/tag;prepared=json.loads((folder/'prepared.json').read_text());runtime=Path(prepared['folder'])/'baseline/fixed/runtime'
        tracefile=runtime/'outputs/cdf_model_ab'/(tag+'_observation.jsonl');trace=list(lines(tracefile));receipt=json.loads((folder/'map_receipt_join.json').read_text())['rows']
        for ordinal,selected in enumerate(d4,1):
            s=selected['selected'];token=s['observation_token'];record=dict(id=tag+'_%02d'%ordinal,tag=tag,stack=stack,ordinal=ordinal,observation_token=token,
               selected_ros_ns=s['ros_ns'],selected_q=s['q'],selected_sensor=s['selected_sensor'],selected_points=s['points'],restorable=False,
               original_D4_sha256=sha(root/'VisCDF_online'/tag/'D4.json'),trace_source=str(tracefile),map_receipts_sha256=sha(folder/'map_receipt_join.json'))
            schedules=[r for r in trace if r['stage']=='scheduled'and r['fields'].get('observation_token')==token]
            ids=set(r['fields'].get('generation_event_id')for r in schedules);ids.discard(None)
            if not ids:
                ids={r['fields'].get('generation_event_id')for r in trace if r['stage']=='generated'and r['fields'].get('observation_token')==token};ids.discard(None)
            record['generation_ids']=sorted(ids)
            if len(ids)!=1:record['reason']='No unique recorded generation identity';states.append(record);continue
            identity=next(iter(ids));starts=[r for r in trace if r['stage']=='generation_started'and r['fields'].get('generation_event_id')==identity]
            generated=[r for r in trace if r['stage']=='generated'and r['fields'].get('generation_event_id')==identity]
            if len(starts)!=1 or len(generated)!=1:record['reason']='Generation start/result not uniquely recorded';states.append(record);continue
            start=starts[0];result=generated[0];inputs=start['fields'];record.update(generation_start=start,generation_result=result)
            if 'measured_seed_q'not in inputs or 'source_trajectory_stamp_ns'not in inputs:
                record['reason']='Original measured branch seed or source trajectory identity missing';states.append(record);continue
            source_stamp=int(inputs['source_trajectory_stamp_ns']);record['source_trajectory_stamp_ns']=source_stamp
            wall=round(start['wall_unix_s']*1e9)
            matches=[r for r in receipt if r['receipt']['node']=='/trajectory_vbc_selector_node'and int(r['receipt']['candidate_stamp_ns'])==source_stamp and int(r['receipt']['received_wall_ns'])<=wall-1000]
            distinct={(r['snapshot_key'],r['snapshot_sha256'])for r in matches};record['exact_source_map_candidates']=[dict(key=k,sha256=h)for k,h in sorted(distinct)]
            if len(distinct)!=1:
                record['reason']='Actual source trajectory has no unique consumed snapshot before generation; no nearest-time replacement';states.append(record);continue
            mapkey,mapsha=next(iter(distinct));chosen=[r for r in matches if r['snapshot_key']==mapkey and r['snapshot_sha256']==mapsha]
            times={int(r['receipt']['query_sim_ns'])for r in chosen}
            if len(times)!=1:record['reason']='Same snapshot has multiple query-age contexts; no implicit replacement';states.append(record);continue
            record.update(restorable=True,reason='Exact generation identity -> exact source trajectory -> unique consumed snapshot',
                          current_q=inputs['measured_seed_q'],points=inputs['points'],snapshot_key=mapkey,snapshot_sha256=mapsha,
                          actual_query_sim_ns=next(iter(times)),map_receipt=chosen[0],
                          state_definition='Actual original generation input measured_seed_q, not the later emitted chosen posture. Reused generation inputs are explicitly tagged.',
                          snapshot_folder=str(folder))
            states.append(record)
    # The requested experiment is a fresh counterfactual at each selection
    # instant, not a replay of an older generation subsequently reused/merged.
    # Keep that older-generation provenance, but freeze actual physical q and
    # the exact most recently consumed planner snapshot at the selection instant.
    generation_inventory=dict(rows=states,scope='Older original generation bindings; not the primary current selection states')
    save(OUT/'VQ/generation_binding_inventory.json',generation_inventory)
    for root,tag,stack in roots:
        selected_rows=[r for r in states if r['tag']==tag]
        if not selected_rows:continue
        folder=root/'windows'/tag;receipts=json.loads((folder/'map_receipt_join.json').read_text())['rows']
        receipts=[r for r in receipts if r['receipt']['node']=='/trajectory_vbc_selector_node'];receipts.sort(key=lambda r:r['receipt']['received_wall_ns'])
        wall=np.asarray([r['receipt']['received_wall_ns']for r in receipts],np.int64)
        pairs=np.genfromtxt(root/'windows/timing'/tag/'clock_pairs.csv',delimiter=',',names=True,dtype=np.int64)
        offset=pairs['wall_unix_ns']-pairs['monotonic_ns'];low=int(offset.min())-5000;high=int(offset.max())+5000
        physics_file=folder/'physics.bin';physics=np.memmap(physics_file,dtype=[('ns','<i8'),('state','<f8',(28,)),('contacts','<u4')],mode='r')
        physics_hash=sha(physics_file);result=json.loads((folder/'result.json').read_text());success=None
        if result['reached']:success=result['clock']['arm_clock_ns']+round(result['arrival_sim_s']*1e9)
        for r in selected_rows:
            r['generation_map_restorable']=r['restorable'];r['restorable']=False
            mono=next(s['selected']['monotonic_ns']for s in json.loads((root/'VisCDF_online'/tag/'D4.json').read_text())['rows']if s['selected']['observation_token']==r['observation_token'])
            a=np.searchsorted(wall,int(mono)+low,side='right')-1;b=np.searchsorted(wall,int(mono)+high,side='right')-1
            r['selection_clock_offset_interval_ns']=[low,high];r['selection_map_alternatives']=[dict(snapshot_key=x['snapshot_key'],snapshot_sha256=x['snapshot_sha256'])for x in receipts[max(0,a):b+1]]
            if a<0 or a!=b:
                r['reason']='No unique latest actually consumed planner snapshot within measured clock uncertainty; no published/nearest replacement';continue
            at=int(np.searchsorted(physics['ns'],r['selected_ros_ns']))
            if at>=len(physics)or int(physics['ns'][at])!=r['selected_ros_ns']:
                r['reason']='Exact selected simulation instant lacks physical1ms state; no interpolated replacement';continue
            chosen=receipts[a];r.update(restorable=True,reason='Exact1ms physical selection state and unique actual-consumption receipt within measured clock interval',
                 current_q=physics['state'][at,14:21].tolist(),current_dq=physics['state'][at,21:28].tolist(),points=r['selected_points'],
                 snapshot_key=chosen['snapshot_key'],snapshot_sha256=chosen['snapshot_sha256'],actual_query_sim_ns=int(chosen['receipt']['query_sim_ns']),
                 map_receipt=chosen,snapshot_folder=str(folder),physical_source_sha256=physics_hash,physical_frame_ns=int(physics['ns'][at]),
                 emitted_after_task_success=success is not None and r['selected_ros_ns']>=success,
                 state_definition='Fresh counterfactual at selection emission: exact physical post-state for that1ms clock and exact last actually consumed planner private snapshot. All strategies receive this same q/map/target set. Original generation and reused observed pose are provenance only; no original callback replay is claimed.')
        del physics
    groups={}
    for stack in('F0L','AV-A'):
        subset=[r for r in states if r['stack']==stack];groups[stack]=dict(total=len(subset),restorable=sum(r['restorable']for r in subset),unrestorable=sum(not r['restorable']for r in subset))
    if groups['F0L']['total']!=50 or groups['AV-A']['total']!=6:raise RuntimeError('Wrong fixed56 selection dataset')
    save(OUT/'VQ/states.json',dict(groups=groups,rows=states,substitution_allowed=False,
         current_q_scope='Exact physical1ms state at selection emission, original generation provenance separately retained. Freeze map contents at its actual recorded query/use context.',
         scene_source='Frozen per-window world_observer.json; no current-world substitution.'))
    print('VQ exact-state restoration',groups,flush=True)

if __name__=='__main__':run()

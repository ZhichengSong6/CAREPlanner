"""Preregister CUBE semantics and enumerate retained bytes, never plan online."""
import gzip
from common32 import *


def run():
    definition=OUT/'DR/CUBE_measurement_definition.json'
    if not definition.exists():
        save(definition,dict(wall_ns=time.time_ns(),before_CUBE_results=True,
             map_resolution_m=.05,free_state=1,occupied_state=2,
             state_decoder='Frozen native_state reader at exact retained snapshot/query time; never substitute a later map',
             neighboring='26-neighbor occupancy adjacency, excluding the FREE cell itself',
             delta_definition='For real obstacle geometry inside a FREE voxel: maximum distance to the union of current OCCUPIED50mm cubes. This bounds the inflation needed for occupied-cube guards; overlap depth inside an isolated FREE voxel alone cannot establish coverage.',
             unbounded_case='No occupied support implies unsupported/infinite coverage radius, not delta0; online gate cannot pass',
             rounding='Use a certified numerical upper bound then ceil to1mm',
             snapshot_scope='All retained full-float audit snapshots in rounds29-31; missing identities/times remain unavailable; consumed and diagnostic all-frame sets separately counted',
             geometry_scope='Recorded true environment geometry offline only; robot configuration/geometry remain the frozen native primitives for rejection replay',
             temporal_scope='Use retained version recording and actual query/use timestamps, separately identified. No future map substitution or inferred publication time',
             CUBE2_denominator=1547,CUBE2_other721_not_assumed_voxel_inflation=True,
             interval_lower_bound_not_actual_channel_width=True,
             no_new_online_permission_until_all_P2_gates=True))
    rows=[];missing=[]
    for rn in (29,30,31):
        root=STUDY/('viscdf_round'+str(rn))
        for folder in sorted((root/'decision_audit').glob('*')):
            if not folder.is_dir():continue
            sources=[]
            for prefix in ('all_float_maps','consumed_float_maps'):
                index=folder/(prefix+'.index.json');container=folder/(prefix+'.sblocks')
                if index.exists():
                    if not container.exists():
                        missing.append(dict(round=rn,tag=folder.name,index=str(index),reason='Retained index has no container'));continue
                    meta=json.loads(index.read_text())
                    sources.append(dict(kind=prefix,index=str(index),index_sha256=sha(index),
                         container=str(container),container_bytes=container.stat().st_size,
                         frames=len(meta['rows']),payload_SHA_list=[r['sha256']for r in meta['rows']]))
            if not sources:continue
            identities=[]
            for name in ['published_decision_payloads.json.gz','complete_map_identity_records.zip','full_maps_preservation.json']:
                p=folder/name
                if p.exists():identities.append(dict(file=str(p),sha256=sha(p)))
            window=root/'windows'/folder.name
            metadata=[]
            for name in ['prepared.json','world_observer.json','result.json']:
                p=window/name
                if p.exists():metadata.append(dict(file=str(p),sha256=sha(p)))
            rows.append(dict(round=rn,tag=folder.name,sources=sources,identity_records=identities,
                 window_metadata=metadata,unique_payloads=len({s for r in sources for s in r['payload_SHA_list']})))
    save(OUT/'CUBE/retained_snapshot_catalog.json',dict(wall_ns=time.time_ns(),rows=rows,
        windows=len(rows),unique_payloads_within_windows=sum(r['unique_payloads']for r in rows),
        missing=missing,definition_sha256=sha(definition),no_map_payload_decoded_yet=True,
        no_scene_or_map_used_by_online_planner=True))
    print('CUBE_RETAINED_CATALOG',len(rows),'windows',sum(r['unique_payloads']for r in rows),'unique-per-window float maps','missing',len(missing),flush=True)


if __name__=='__main__':run()

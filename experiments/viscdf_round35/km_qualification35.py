"""Diagnostic-only replacement for the sensor-write provenance requirement."""
import hashlib
import json
from pathlib import Path

import numpy as np

from common35 import OUT, R34, read, save, sha


def lines(path):
    with path.open() as source:
        return [json.loads(row) for row in source if row.strip()]


def proof(folder, replay34=False):
    """Test all six user-approved conditions without touching the runtime guard."""
    from cube_inputs32 import source_world, tracking_bytes
    from window_score import PHYSICS, native_grids
    from round26_common import CONTROLLER

    allowed = R34 if replay34 else OUT
    if folder.parent != allowed/'windows':
        raise RuntimeError('Unregistered diagnostic evidence root')
    prepared=read(folder/'prepared.json')
    row=read(Path(prepared['environment']['CARE_ROUND25_REGISTRATION_FILE']))['rows'][prepared['index']]
    if row.get('user_stack')!='F0L-KM' or not row.get('known_map_diagnostic') or row['native_record']!='native_F0L_KM.json':
        raise RuntimeError('The granted scope excludes every other build')
    if (folder/'diagnostic_abort.json').exists() or (allowed/'online_stop.json').exists() or (allowed/'SAFETY/stop.json').exists():
        raise RuntimeError('Diagnostic abort or safety stop is present')
    source=source_world(allowed,folder.name)
    grid_coordinates=np.indices((38,38,23)).reshape(3,-1).T*.05+[-.95,-.95,0.]
    occupied=np.isclose(grid_coordinates[:,2],0)
    for box in source['boxes']:
        occupied |= (abs(grid_coordinates-box['center'])<=np.asarray(box['size'])/2+.025+1e-12).all(axis=1)
    truth=np.where(occupied,2,1).astype(np.uint8)
    grid_file=folder/'km_initial_lattice.bin'
    expected=read(folder/'KM_expected.json')
    initialized=read(folder/'KM_live_init.json')
    if (grid_file.read_bytes()!=truth.tobytes() or sha(grid_file)!=expected['grid_sha256'] or
            source['sha256']!=row['generated_world_sha256'] or
            initialized['exact_grid_match'] is not True or initialized['prior_cells']!=1227 or
            initialized['unknown']!=0 or initialized['occupied']!=int(occupied.sum())):
        raise RuntimeError('Native startup failed the exact known-map and separate prior invariant')
    result=read(folder/'result.json')
    if not result.get('unknown_evidence_empty') or result.get('safety_pass') is not True:
        raise RuntimeError('Known-map safety scorer did not certify an empty UNKNOWN set')
    bag=Path(result['raw_run_directory'])/'geometry_observations.bag'
    maps=native_grids(bag)
    if not maps or any(not np.array_equal(states,truth) for _,_,states,_ in maps):
        raise RuntimeError('Recorded map frame differs from geometry')
    published=lines(folder/'float_map.tracking.jsonl')
    lower=result['clock']['arm_clock_ns']
    upper=result['clock']['cutoff_ros_ns']
    active_publications=[p for p in published if lower<=int(p['map_stamp_ns'])<=upper]
    if not active_publications:
        raise RuntimeError('Published map audit is missing')
    for item in published:
        actual=hashlib.sha256(tracking_bytes(truth,item['map_version'])).hexdigest()
        if actual!=item['tracking_bytes_sha256']:
            raise RuntimeError('Published native grid failed the independent geometry check')
    trace=Path(prepared['changes']['CARE_SENSOR_GATE_TRACE'])
    events=lines(trace)
    invalid=[event for event in events if event['event']=='invalid_initial_map']
    if (len(invalid)!=1 or any(event['event'] not in ('started','invalid_initial_map','finished') for event in events) or
            invalid[0]['state']['forwarded']!=0 or invalid[0]['state']['armed'] or
            invalid[0]['state']['prearm_occupied_cells']!=int(occupied.sum()) or
            any(x.get('state',{}).get('forwarded',0)!=0 for x in events)):
        raise RuntimeError('Sensor ingress differs from the approved diagnostic fixture')
    baseline=read(allowed/'c/native_F0L_scope2.json')
    candidate=read(allowed/'c/native_F0L_KM.json')
    original={Path(k).name:v['sha256'] for k,v in baseline['binaries'].items()}
    diagnostic={Path(k).name:v['sha256'] for k,v in candidate['binaries'].items()}
    if set(original)!=set(diagnostic) or {k for k in original if original[k]!=diagnostic[k]}!={'confidence_map_node'}:
        raise RuntimeError('Planner or guard binary differs from F0L')
    verified=read(folder/'live_attestation.json')
    nodes=verified['nodes']
    expected_nodes={'/local_sparse_scp_planner_node':'local_sparse_scp_planner_node',
                    '/trajectory_execution_manager_node':'trajectory_execution_manager_node',
                    '/trajectory_vbc_selector_node':'trajectory_vbc_selector_temporal_cluster_node',
                    '/execution_vbc_audit/trajectory_vbc_selector_node':'trajectory_vbc_selector_temporal_cluster_node',
                    '/confidence_map_node':'confidence_map_node'}
    control=read(folder/'controller_fingerprint.json')
    observer=read(R34/'DA/KM_observer_geometry.json')
    if (verified['native_manifest_sha256']!=prepared['native_manifest_sha256'] or
            control['actual_fingerprint']!=CONTROLLER or control['qualified'] is not True or
            any(nodes[node]['sha256']!=diagnostic[binary] for node,binary in expected_nodes.items()) or
            prepared['changes'].get('CARE_GEOMETRY_LIBRARY')!=observer['file'] or
            sha(observer['file'])!=observer['sha256'] or
            sum(t['poses'] for t in observer['tests'] if t['distance_cell_link_bytes_identical'])!=4096):
        raise RuntimeError('Actual planner, controller, or exact observer proof changed')
    phy=np.memmap(folder/'physics.bin',dtype=PHYSICS,mode='r')
    active=phy[(phy['ns']>=lower)&(phy['ns']<=upper)]
    leak=read(folder/'NOLEAK.json')
    if (len(active)<60000 or int(active['ns'][0])-lower>1_000_000 or upper-int(active['ns'][-1])>1_000_000 or
            np.any(np.diff(active['ns'])!=1_000_000) or not np.isfinite(active['states']).all() or
            np.any(active['contacts']) or result['original_continuations'] or not leak['qualified'] or leak['forbidden']):
        raise RuntimeError('Incomplete 1 ms stream, contact, continuation or trace failure')
    heartbeat=lines(folder/'supervisor_heartbeat.jsonl')
    values=np.asarray([h['backlog_sim_s'] for h in heartbeat if h['ready'] and lower<=h['simulation_ns']<=upper],float)
    if len(values)<2 or not np.isfinite(values).all() or np.min(values)<0 or np.max(values)>.200:
        raise RuntimeError('Missing supervisor data or the original 200 ms ceiling was crossed')
    return dict(qualified=True, tag=folder.name, diagnostic_only=True, unknown_cells=0,
                recorded_map_frames=len(maps),publisher_frames=len(published),active_publisher_frames=len(active_publications),
                lattice_sha256=sha(grid_file),publisher_receipt_sha256=sha(folder/'float_map.tracking.jsonl'),
                sensor_gate_invalid=1,sensor_gate_rays_forwarded=0,sensor_gate_trace_sha256=sha(trace),
                native_sensor_write_journal='not applicable to this approved diagnostic fixture',
                planner_and_native_guard_match_F0L=True,controller_fingerprint=CONTROLLER,observer_equivalence_poses=4096,
                physical_frames=len(active),physical_sha256=sha(folder/'physics.bin'),no_leak_sha256=sha(folder/'NOLEAK.json'),
                supervisor_samples=len(values),backlog_p99_ms=float(np.percentile(values,99))*1000,
                backlog_max_ms=float(values.max())*1000)


def optical(folder,d4path,final_ns):
    from reuse35 import adapted
    established=proof(folder)
    certificate=folder/'KM35_qualification.json'
    save(certificate,established)
    digest=sha(certificate)

    def diagnostic_stream(source):
        from sensor_write_results import WIRE
        if Path(source)!=folder or established['sensor_gate_rays_forwarded']!=0 or sha(certificate)!=digest:
            raise RuntimeError('Verified zero-input evidence changed')
        return np.empty(0,dtype=WIRE),[dict(file=str(certificate),sha256=digest,records=0,
            evidence='verified absence of forwarded sensor input under the authorized diagnostic fixture')]

    d4=adapted('sensor_write_results', [('a,receipts=load(folder)','a,receipts=diagnostic_stream(folder)')],
               diagnostic_stream=diagnostic_stream).add(folder,d4path,final_ns)
    d4.update(KM35_proof_sha256=digest, sensor_write_scope='Diagnostic-only verified zero sensor input; no native sensor-write journal')
    save(d4path,d4)


def qualified_optics(folder,d4):
    file=folder/'KM35_qualification.json'
    return (file.is_file() and read(file).get('qualified') is True and
            d4.get('KM35_proof_sha256')==sha(file) and d4.get('sensor_write_records')==0)


def enable():
    from km_records import enable as empty_grid, instrument
    empty_grid()
    instrument('online_viscdf_audit', [
        ('    from sensor_write_results import add','    from km_qualification35 import optical as add'),
    ])
    instrument('qualify_records', [
       ("        columns[name]=good", """        if name in ('d_min_m','penetration_upper_mm') and value is None:
            mode_row=registry['rows'][prepared['index']]
            good=bool(mode_row.get('known_map_diagnostic') and result.get('unknown_evidence_empty'))
        columns[name]=good"""),
       ("    sensor_rows,sensor_receipts=sensor_writes(folder)\n    if not d4.get('sensor_write_receipts'):errors.append('Missing accepted-FREE provenance receipts')",
        """    from km_qualification35 import qualified_optics
    if not qualified_optics(folder,d4):
        errors.append('Registered KM diagnostic-only provenance proof missing or mismatched')
    columns['sensor_write_provenance']='Round35 diagnostic-only six-condition proof'"""),
    ])

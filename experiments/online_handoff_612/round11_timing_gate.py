"""Produce the round-eleven renderer and physical-time gate from retained source measurements."""
import argparse
import csv
import json
from pathlib import Path

from round11_host import save, sha
from round11_layer_probe import REL, ROOT
from round11_render_report import fold
from round11_audit_events import summarize as audit_windows
from round11_timing_diagnostics import summarize as summarize_load


def read(path):
    return json.loads(path.read_bytes())


def rows_and_errors(directory):
    manifest = read(directory / 'renderer_trial.json')
    command = manifest['argv']
    root = Path(command[command.index('--workspace')+1])
    tag = command[command.index('--tag')+1]
    case = root / '.runtime_tmp' / tag
    script = case / 'baseline/fixed/runtime/outputs/c5_5_vbc_gcdf_regime'
    csv_map = next(script.glob('*/run/round11_csv_topics.tsv'))
    with csv_map.open() as stream:
        expected = list(csv.reader(stream, delimiter='\t'))
    evidence = [row for p in sorted(directory.glob('csv_shard_*.json')) for row in read(p)]
    if len(expected) != len(evidence) or set(map(tuple,expected)) != {(r['topic'],r['path']) for r in evidence}:
        raise ValueError('The declared topic manifest does not match the four actual subscribers')
    return dict(tag=tag, topics=len(evidence), received_messages=sum(r['messages'] for r in evidence),
            positive_topics=sum(r['messages']>0 for r in evidence),
            errors=[dict(topic=r['topic'],errors=r['errors']) for r in evidence if r['errors']],
            topic_manifest_sha256=sha(csv_map),
            shard_sha256={p.name:sha(p) for p in sorted(directory.glob('csv_shard_*.json'))},
            supervisor=read(case/'supervisor.cleanup.json'))


def gate(root, timing_tag):
    fold(root)
    d = root / REL
    audits=audit_windows(root,d);summarize_load(d)
    candidate = next(p for p in (d/'layers').glob('layer4_*') if p.name.endswith(timing_tag))
    elapsed = read(candidate/'task_clock.json')
    before = read(candidate/'ros_topics_before.json')
    install = read(candidate/'runtime_install.json')
    controls = rows_and_errors(candidate)
    bounds = elapsed['cutoff_rtf_interval']
    depth = read(d/'equivalence/software_rgb_versus_hardware_rgb/comparison.json')
    removal = read(d/'equivalence/hardware_rgb_versus_hardware_depth/comparison.json')
    env = dict(CARE_RENDERER='hardware', CARE_ENABLE_RGB='false', CARE_WINDOW_CLOCK='sim',
               CARE_ROUND11_TIMING_OPT='true',CARE_ROUND11_FULL_CPU_ISOLATION='true',CARE_ROUND11_PREARM_WALL_S='90')
    comparison=(d/'equivalence/wrist_supplement/software_rgb_versus_hardware_depth/comparison.json')
    extra=read(comparison) if comparison.exists() else None
    q_depth = all(v['depth_fraction_within_1mm']>=.999 and not v['pose_head_bad'] for v in (depth,removal))
    q_map = all(v['grid_difference_fraction']<=.001 and not v['pose_grid_bad'] for v in (depth,removal))
    evidence = read(d/'load_layers.json')['rows']
    full_rgb = [x for x in evidence if x['layer']==4 and x['requested_rgb']]
    required_phys=before['gazebo_physics']
    if any(x['rgb_clients_before'] or x['rgb_clients_after'] for x in full_rgb):
        raise ValueError('A recorded production subscriber uses RGB')
    zero = bool(full_rgb) and all(x['rgb_clients_before']==x['rgb_clients_after']==0 for x in full_rgb)
    ray_parameters = [s for s in before['gazebo_sensors'] if s['kind']=='depth']
    geom = read(d/'geometry_identity.json')
    clock_source=before['publishers'].get('/clock')
    qualify=all((q_depth,q_map,zero,elapsed['renderer_matches'],install['full_cpu_isolation'],install['timing_opt'],
             abs(elapsed['exact_task_sim_s']-60.)<=1e-9, bounds[0]>=.9, not controls['errors'],
             controls['supervisor'].get('remaining')==[], len(ray_parameters)==8,
             required_phys['success'],required_phys['time_step_s']==.001,
             required_phys['maximum_update_hz']==1000., clock_source==['/gazebo'],
             geom['unchanged_links_joints_collisions_inertias_optics'],geom['collision_urdf_bytes_match_fixed_mask']))
    result=dict(qualified=qualify,qualification_scope="Physical clock rate and renderer/data equivalence for this simulation host.",
        qualified_task=audits[timing_tag]["strict_success"],original_overall_safe=audits[timing_tag]["original_overall_safe"],
        task_audit_result=audits[timing_tag],source_trial=timing_tag,renderer=elapsed['gzserver_renderer'],
        depth_equivalence_passed=q_depth,map_equivalence_passed=q_map,rgb_zero_subscribers=zero,
        full_sim_seconds=elapsed['exact_task_sim_s'], measured_rtf=elapsed['rtf'], exact_60s_rtf_interval=bounds,
        timing_opt=install['timing_opt'], launch_env=env,simulation_clock_publisher=clock_source,
        physics=required_phys,depth_topics=ray_parameters,actual_recorders=controls,geometry=geom,
        depth_pixel_and_grid_comparisons={
             'software_hardware_with_rgb':[depth['depth_valid_union'],depth['depth_bad'],depth['grid_pose_union'],depth['grid_pose_differences']],
             'hardware_with_and_without_rgb':[removal['depth_valid_union'],removal['depth_bad'],removal['grid_pose_union'],removal['grid_pose_differences']]},
        supplemental_wrist= None if extra is None else dict(poses=extra['poses'],valid_union=extra['depth_valid_union'],
             bad=extra['depth_bad'],grid_union=extra['grid_pose_union'],grid_bad=extra['grid_pose_differences'],
             wrist_heads=[{'head':v['head'],'valid_union':v['valid_union'],'bad':v['bad']} for v in extra['pixel_pose_heads'] if v['head'].startswith('EE_')]),
        evidence=dict(timing=str(candidate/'task_clock.json'),task_clock_sha256=sha(candidate/'task_clock.json'),
            full_stack_sensor_graph=str(candidate/'ros_topics_before.json'),manifest=str(candidate/'runtime_install.json'),
            all_loads=str(d/'load_layers.csv'),software_hardware=str(d/'equivalence/software_rgb_versus_hardware_rgb/comparison.json'),
            rgb_removed=str(d/'equivalence/hardware_rgb_versus_hardware_depth/comparison.json')))
    save(d/'gate.json',result)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--workspace',type=Path,default=ROOT)
    p.add_argument('--tag',default='c621a1hwi');args=p.parse_args()
    result=gate(args.workspace,args.tag)
    print(json.dumps({k:result[k] for k in ('qualified','measured_rtf','exact_60s_rtf_interval','source_trial')}))

"""Bind static FREE attribution to a conservative whole-object clearance."""
import gzip
import json
import time
from common33 import OUT, R32, read, save, sha


def run():
    background=OUT/'SAFE/free_attribution.json'
    separation=OUT/'SAFE/physical_clearance_libfcl.json'
    proof=read(separation)
    if not read(background)['counts']['windows']:
        raise ValueError('Incomplete FREE replay')
    case_min={}
    missing=set()
    scenes=set()
    bad_candidates=[]
    for f in sorted((OUT/'SAFE/free_windows').glob('*.json.gz')):
        window=json.loads(gzip.decompress(f.read_bytes()))
        scene_cells=[r for r in window['rows'] if r['source']=='scene_box']
        if not scene_cells:
            continue
        tag=window['tag']
        path=OUT/'SAFE/physical_windows_libfcl'/(tag+'.json')
        if not path.exists():
            missing.add(tag)
            continue
        distances=read(path)
        object_ranges={r['name'] for r in scene_cells}
        scene={k:distances['rows'][k] for k in object_ranges}
        scenes.add(distances['world']['sha256'])
        known=min(scene.values(),key=lambda r:r['minimum_mm'])
        record=dict(minimum_mm=known['minimum_mm'],witness_ns=known['ns'],
                    object_count=len(object_ranges),false_free_rows=len(scene_cells))
        case_min[tag]=record
        if known['minimum_mm']<5:
            bad_candidates.append(dict(tag=tag,**record))
    row=min(case_min,key=lambda key:case_min[key]['minimum_mm'])
    outcome='NO_MEASURED_SUB5' if not bad_candidates and not missing else 'REQUIRES_RESOLUTION'
    save(OUT/'SAFE/decision.json',dict(decided_wall_ns=time.time_ns(),status=outcome,
        affected_with_physics=len(case_min),unique_recorded_worlds=len(scenes),
        full_window_clearance_lower_mm=case_min[row]['minimum_mm'],witness_tag=row,
        missing_in_physical_scope=sorted(missing),potential_threshold_witnesses=bad_candidates,
        per_window=case_min,physical_sha256=sha(separation),free_sha256=sha(background),
        original_25mm_witness_sha256=sha(R32/'CUBE/CUBE1_literal_cell_depth.json'),
        physics_scope=proof['scope'],
        method='At any measured time, clearance to the portion of an object inside a FREE cell is at least clearance to the whole object. Minimum over all recorded times is a conservative lower bound for the FREE interval subset.',
        cause='FREE scene boxes are flagged observed without startup or explicit mask support. Archived state alone cannot distinguish ray endpoint quantization, unobserved neighborhood occupancy or a specific ray failure.',
        can_claim_collision_safety_beyond_retained_samples=False))
    print('ROUND33_SAFETY',outcome,len(case_min),case_min[row]['minimum_mm'],flush=True)


if __name__=='__main__':
    run()

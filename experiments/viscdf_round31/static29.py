"""Read-only deployment precheck, no simulator and no dependency tracing."""
from xml.etree import ElementTree as ET
import argparse
from round26_common import *

def run():
    from register_windows import register
    profiles=register('SMOKE');rows=[]
    binding=json.loads((OUT/'build/stock_output_gate.json').read_text())
    assert sha(binding['file'])==binding['sha256']
    assert json.loads((OUT/'controller/baseline.json').read_text())['fingerprint']==CONTROLLER
    mask=STUDY/'612_round11/b/phase_e_fixed_mount_voxels.json';data=json.loads(mask.read_text())
    assert len(data['voxels'])==22 and len({tuple(r['index']if isinstance(r,dict)else r)for r in data['voxels']})==22
    assert sha(mask)=='d58678daaf20d265a8f1c823b7d8d4bdead6218af776b41f912606ee7a01edc0'
    expected_model='4f395926fa79c29474be8748cef4733ec400d155cd8fadb76c632c2838864002'
    for row in profiles:
        native=json.loads((OUT/'c'/row['native_record']).read_text());tree=Path(native['source_tree'])
        for rel,h in native['changed_sources'].items():assert sha(tree/rel)==h,rel
        for b in native['binaries'].values():assert sha(b['file'])==b['sha256']
        smoke=OUT/'SMOKE/qualified'/('%s_%02d.json'%(row['report_stack'],row['generated_scene_index']))
        deployed=json.loads(smoke.read_text());assert deployed['qualified']
        record=json.loads((OUT/'windows'/deployed['tag']/'prepared.json').read_text())
        runtime=Path(record['folder'])/'baseline/fixed/runtime'
        model=runtime/'src/care_visibility_cdf/checkpoints/hierarchical9_r1_scratch50k/final.pt'
        assert sha(model)==expected_model
        entry=runtime/'devel/setup.bash';assert entry.is_file()
        urdf=runtime/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf'
        mesh_files=[]
        mesh_nodes=ET.parse(urdf).findall('.//mesh')+ET.parse(runtime/'src/arm_description/urdf/Arm.urdf').findall('.//mesh')
        for m in mesh_nodes:
            uri=m.attrib['filename'];assert uri.startswith('package://arm_description/')
            rel='src/arm_description/'+uri[len('package://arm_description/'):];p=runtime/rel
            assert sha(p)==sha(FROZEN_AVX/rel)
            mesh_files.append(dict(file=str(p),sha256=sha(p)))
        world=Path(row['generated_world']);assert sha(world)==row['generated_world_sha256'];ET.parse(world)
        rows.append(dict(mode=row['report_stack'],scene=row['generated_scene_index'],passed=True,native_manifest_sha256=sha(OUT/'c'/row['native_record']),model_sha256=sha(model),catkin_entry_sha256=sha(entry),mask_sha256=sha(mask),audit_library_sha256=sha(binding['file']),mesh_files=mesh_files,world_sha256=sha(world)))
    r=dict(qualified=len(rows)==16,wall_ns=time.time_ns(),kind='static_no_simulator',rows=rows,scope='File/content, controller registration, mesh, world parse and exact22-mask identity. Live controller/environment and mask geometry are additionally verified by actual smoke. Does not claim live startup.')
    save(OUT/'PREFLT/static'/('check_'+str(r['wall_ns'])+'.json'),r);save(OUT/'PREFLT/latest_static.json',r)
    print('STATIC16 PASS',flush=True);return r
if __name__=='__main__':run()

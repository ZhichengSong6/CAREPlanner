"""Exercise actual scene readers on all39 without ROS/Gazebo or model training."""
import json,time
from pathlib import Path
import numpy as np
from runtime_common import OUT,STUDY,sha,save
from scene_schema import normalize,generated,validate_world,surface_mask

def run():
    from verify_gen import run as bindings
    bindings()
    from a1_oracle import Oracle
    from online_viscdf_audit import scene_labels
    oracle=Oracle();data=json.loads((OUT/'GEN/final_manifest.json').read_text());rows=[]
    mask=json.loads((STUDY/'612_round11/b/phase_e_fixed_mount_voxels.json').read_text())['voxels']
    mask_ids=[int(np.ravel_multi_index(v['index'],(38,38,23)))for v in mask];assert len(set(mask_ids))==22
    # Legacy empty/single-box formats share the same surface predicate.
    empty=normalize(dict(box=None,world='fixture',world_sha256='fixture'));assert not empty['obstacles']
    one=normalize(dict(box=dict(center_m=[0.,0.,0.],size_m=[.1,.2,.3]),world='fixture',world_sha256='fixture'))
    hit,_=surface_mask([[.05,0,0],[0,0,0]],one['obstacles'],1e-9);assert hit.tolist()==[True,False]
    for scene in data['scenes']:
        cfg=generated(scene['world_file'],scene['scene_sha256'],scene['obstacles']);parsed=validate_world(cfg)
        assert normalize(parsed)['obstacles']==cfg['obstacles']
        with np.load(scene['native50_path_file'])as z:q=z['q'][[0,-1]].copy()
        lab=scene_labels(oracle,q,np.array([[.1,.1,.5],[.2,-.1,.6]]),scene['world_file'])
        assert all(lab[k].shape==(2,8)and lab[k].dtype==bool for k in('O1','O2','O3'))
        points=np.asarray([np.asarray(b['center_m'])+np.asarray(b['size_m'])/2 for b in cfg['obstacles']])
        hit,_=surface_mask(points,cfg['obstacles'],1e-9);assert hit.all()
        save(OUT/'LOGF/configs'/('%02d.json'%scene['index']),cfg)
        rows.append(dict(scene=scene['index'],case=scene['case'],category=scene['category'],boxes=len(cfg['obstacles']),
            recorder_schema=True,launcher_scene_binding=True,prearm_model_descriptor=True,
            S6_mask=True,metric_world_reader=True,offline_O3_reader=True,frozen_witness=True,
            world_sha256=sha(scene['world_file']),passed=True))
        print('LOGF',scene['index'],'PASS',len(cfg['obstacles']),'boxes',flush=True)
    assert len(rows)==39
    result=dict(qualified=True,wall_ns=time.time_ns(),rows=rows,legacy_empty_and_single_box_passed=True,
        consumer_functions=['scene_schema.normalize/generated/validate_world','static_scene_monitor_multi.surface_mask',
            'harness.round22_runtime.install generated scene binding','harness.round22_prearm.attest normalized model descriptors',
            'window_score.score native22-mask contract','online_viscdf_audit.scene_labels'],
        scope='Real39 world/box/path artifacts, actual O3 mesh reader at two endpoint poses per scene, original22-mask dimensions; ROS transport/model-state services remain the rehearsal test, not fabricated offline.')
    save(OUT/'LOGF/precheck.json',result);save(OUT/'qualification/LOGF.json',dict(qualified=True,scene_count=39,proof_sha256=sha(OUT/'LOGF/precheck.json')))
    print('LOGF39 PASS; no task window',flush=True)

if __name__=='__main__':run()

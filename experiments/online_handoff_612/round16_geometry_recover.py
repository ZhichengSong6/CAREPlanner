"""Re-materialize only checksum-bound donor geometry, never old trial archives."""
import argparse,hashlib,subprocess
from pathlib import Path
from run_round8_regression import STUDY,load,save
from round16_evidence import X

def recover(root):
 w=Path(__file__).resolve().parents[2];manifest=load(w/'experiments/phase_e_static_baseline_20261030/source_manifest.json')
 entries={e['path']:e for e in manifest['files']};rel='src/arm_description/urdf/Arm.urdf';expected=entries[rel]['sha256']
 for tag in X:
  actual=load(root/STUDY/'612_round15/x/timing'/tag/'runtime_install.json')['source_robot_sha256']
  if actual!=expected:raise ValueError('Donor render source differs from published geometry: '+tag)
 paths=['src/arm_description/urdf/Arm.urdf','src/arm_description/urdf/Arm_with_self_filter_collision.urdf',
        'src/arm_description/worlds/maixsense_empty.world','src/care_confidence_map/config/confidence_map_static_box_ray.yaml']
 payload={}
 for rel in paths:
  e=entries[rel];data=subprocess.check_output(['git','cat-file','blob',e['git_blob']],cwd=w)
  if hashlib.sha256(data).hexdigest()!=e['sha256']:raise ValueError('Published Git blob checksum differs: '+rel)
  payload[rel]=data
 mesh_root=root/'src/arm_description/meshes'
 for rel,e in entries.items():
  if rel.startswith('src/arm_description/meshes/') and e.get('sha256'):
   path=root/rel
   if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=e['sha256']:raise ValueError('Donor mesh asset differs: '+rel)
 for tag in X:
  rt=root/'.runtime_tmp'/tag/'baseline/fixed/runtime'
  for rel,data in payload.items():
   dst=rt/rel;dst.parent.mkdir(parents=True,exist_ok=True);dst.write_bytes(data)
  meshes=rt/'src/arm_description/meshes'
  if not meshes.exists():meshes.symlink_to(mesh_root,target_is_directory=True)
  save(rt/'geometry_recovery.json',dict(tag=tag,only_geometry=True,trial_recording_restored=False,
      source_robot_sha256=expected,files={rel:hashlib.sha256(data).hexdigest() for rel,data in payload.items()}))
 big=root/'.runtime_tmp/c621_sources/phase_e/src/care_confidence_map/config/confidence_map_static_box_ray.yaml';big.parent.mkdir(parents=True,exist_ok=True);big.write_bytes(payload[paths[-1]])
 save(root/STUDY/'612_round16/resume/geometry_recovery.json',dict(tags=list(X),only_geometry=True,robot_sha256=expected,
      basis='Recorded source_robot_sha256 equals published source manifest; all restored URDF/world/config Git blobs SHA256 matched. Mesh assets linked in place, no archive retained.'))

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);recover(p.parse_args().workspace)

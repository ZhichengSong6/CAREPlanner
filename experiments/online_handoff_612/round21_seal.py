"""Seal retained original sets and final stop/PG scope without deleting data."""
import argparse,json,time
from pathlib import Path
from zipfile import ZipFile
from round21_protocol import stage,R1,R2,W
from run_round8_regression import load,save,digest
from project_storage_budget import project_bytes

TAGS=['c631oldxrprime014e1','c631oldxrprime014e2','c631oldxrprime014e3','c631oldlv4014e1']
def run(root):
 out=stage(root)
 if not load(out/'safety/user_confirmed_stop.json')['no_further_online_windows']:raise ValueError('Stop must remain active')
 manifests=[]
 for tag in TAGS:
  retained=out/'retained'/tag;snap=out/'snapshots'/tag
  with ZipFile(retained/'minimal_raw.zip') as z:
   if z.testzip() is not None:raise ValueError('Minimum original ZIP CRC failure')
   names=z.namelist()
  required=['_observation.jsonl','_occlusion.jsonl','_scene.jsonl']
  if 'xrprime' in tag:required.append(tag+'.jsonl')
  for suffix in required:
   if not any(n.endswith(suffix) for n in names):raise ValueError('Missing raw sidecar '+suffix)
  files=list(retained.glob('*'))+[p for p in snap.glob('*') if p.is_file() and ('retained.' in p.name or p.name.endswith(('.json','.jsonl')))]
  files=[p for p in files if p.is_file() and p.name not in ('completion_manifest.json',)]
  rr=[dict(path=str(p.relative_to(root)),bytes=p.stat().st_size,sha256=digest(p)) for p in sorted(files)]
  joins=load(retained/'stage_snapshot_joins.json')
  if joins['signed']!=joins['complete']:raise ValueError('Not every signed owner has exact full-confidence snapshots')
  r=dict(tag=tag,files=rr,canonical_minimum_bytes=sum(x['bytes'] for x in rr),minimum_raw_includes_float_maps=True,
   capture_signed=joins['signed'],unique_complete_stage_joins=joins['complete'],raw_sidecars=names,
   shared_geometry_library=dict(path=str(out/'views/library.npz'),sha256=digest(out/'views/library.npz')),
   preserve_until_inline_report_completed=True,original_numerical_frames_lost=0,online_stop_preserved=True)
  save(retained/'completion_manifest.json',r);manifests.append({k:v for k,v in r.items() if k not in ('files','raw_sidecars','shared_geometry_library')})
 # Preserve previous dual-scope PG work as a comparison; user chose R1.
 save(out/'pg/final_scope.json',dict(user_choice='R1 r(0)',R1_stop=load(out/'pg/R1/stop.json'),
  PG_star_qualified_under_R1=False,old_table_comparison_only=True,XDg_not_run='Global online stop; additionally no R1-qualified PG star',
  mainline_prior_changed=False,mainline_prior_cells=291))
 if digest(W/'src/care_confidence_map/config/brake_start_envelope_r1.json')!=R1:raise ValueError('Mainline R1 bytes changed')
 result=dict(wall_ns=time.time_ns(),mainline_R1=R1,R2_not_promoted=R2,windows=manifests,allocated_project_bytes=project_bytes(root),
  peak_upper_bytes=load(out/'disk/upper_peak.json')['peak_upper_bytes'],all_online_stopped=True,no_further_online_windows_this_round=True,
  scope='Canonical original set includes full floating numerical snapshot streams, not just the native/supplement ZIP sizes. Files remain in their existing locations, no cold archive relocation.')
 save(out/'retained/completion.json',result);print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);run(p.parse_args().root)

"""Delete unread full-map frames after derivation; byte-copy all consumed native blocks unchanged."""
import argparse,hashlib,json,os,re,struct
from pathlib import Path
from zipfile import ZipFile
from round18_protocol import stage,enabled
from round18_snapshots import records,blob
from run_round8_regression import load,save,digest
from slow_motion_attribution import messages

FIELDS=('map_stamp_ns','native_grid_stamp_ns','grid_stamp_ns','map_ns')

def run(root,tag):
 enabled('CARE_ROUND18_PRUNE_UNREAD_MAP_FRAMES');out=stage(root);dest=out/'retained'/tag;source=out/'snapshots'/tag;prefix=source/'float_map';receipt=Path(str(prefix)+'.minimal.json')
 if receipt.exists():return load(receipt)
 if not (dest/'manifest.json').exists():raise ValueError('Completed raw original must be retained first')
 manifest=load(dest/'manifest.json');archive=dest/'native_original.zip'
 if digest(archive)!=manifest['native_raw_zip_sha256']:raise ValueError('Retained raw native archive differs')
 needed_keys={r['snapshot_key'] for r in records(Path(str(prefix)+'.queries.jsonl'))};needed_stamps=set()
 for r in records(Path(str(prefix)+'.monitor_inputs.jsonl')):needed_stamps.add(int(r['map_stamp_ns']))
 for event in records(dest/'native_events.jsonl'):
  needed_stamps.update(int(v) for v in re.findall(r'(?:map_stamp_ns|native_grid_stamp_ns|grid_stamp_ns|map_ns)=(\d+)',event.get('text','')))
 for r in load(dest/'maps.json')['checkpoints']:needed_stamps.add(int(r['map_stamp_ns']))
 with ZipFile(archive) as z:
  for name in ('candidate_admission_status','verification_outcome','candidate_vbc_summary','execution_vbc_summary','tracker_summary'):
   if 'run/'+name+'.csv' not in z.namelist():continue
   for t,f in messages(z,name):
    for k in FIELDS:
     try:needed_stamps.add(int(f[k]))
     except (KeyError,ValueError):pass
 for r in records(Path(str(prefix)+'.tracking.jsonl')):
  if int(r['map_stamp_ns']) in needed_stamps:needed_keys.add(r['snapshot_key'])
 versions=records(Path(str(prefix)+'.versions.jsonl'));needed_sha={r['sha256'] for r in versions if r['snapshot_key'] in needed_keys}
 if not needed_keys.issubset({r['snapshot_key'] for r in versions}):raise ValueError('Consumed full snapshot identity missing')
 stagejoin=dest/'stage_snapshot_joins.json'
 if stagejoin.exists():needed_sha.update(load(stagejoin)['used_full_snapshot_hashes'])
 gcdf=records(Path(str(prefix)+'.gcdf.jsonl'));cloud_stamps={int(r['map_stamp_ns']) for r in gcdf if int(r.get('map_stamp_ns',0))>0}
 reports=[];removed=[]
 def compact(index_file,input_file,target_index,target_file,selected):
  rows=records(index_file);chosen=[r for r in rows if selected(r)];kept=[];before=input_file.stat().st_size
  tmp=Path(str(target_file)+'.tmp')
  with input_file.open('rb') as f,tmp.open('wb') as g:
   for r in chosen:
    payload=blob(str(input_file),int(r['offset']),r['sha256']) # validates full float payload
    f.seek(int(r['offset']));header=f.read(16);raw,n=struct.unpack('<QQ',header);packed=f.read(n)
    if len(payload)!=raw or len(packed)!=n:raise ValueError('Native block length differs')
    nr=dict(r,original_offset=r['offset'],offset=g.tell());g.write(header);g.write(packed);kept.append(nr)
  os.replace(tmp,target_file)
  with target_index.open('w') as f:
   for r in kept:f.write(json.dumps(r,separators=(',',':'))+'\n')
  report=dict(original_file=str(input_file),original_bytes=before,original_sha256=digest(input_file),retained_file=str(target_file),retained_sha256=digest(target_file),retained_bytes=target_file.stat().st_size,
   total_frames=len(rows),kept_frames=len(kept),removed_frames=len(rows)-len(kept),full_uncompressed_hashes_verified=True,no_recompression=True)
  reports.append(report);removed.append(input_file)
  return kept
 index_file=Path(str(prefix)+'.index.jsonl');cloud_index=Path(str(prefix)+'.clouds.jsonl')
 compact(index_file,Path(str(prefix)+'.lz4blocks'),Path(str(prefix)+'.retained.index.jsonl'),Path(str(prefix)+'.retained.lz4blocks'),lambda r:r['sha256'] in needed_sha)
 if cloud_index.exists():
  clouds=records(cloud_index)
  if not cloud_stamps.issubset({int(r['map_stamp_ns']) for r in clouds}):raise ValueError('Consumed GCDF floating cloud missing')
  compact(cloud_index,Path(str(prefix)+'.clouds.lz4blocks'),Path(str(prefix)+'.retained.clouds.jsonl'),Path(str(prefix)+'.retained.clouds.lz4blocks'),lambda r:int(r['map_stamp_ns']) in cloud_stamps)
 result=dict(tag=tag,blocks=reports,consumed_sources_preserved=True,all_service_queries_monitors_solver_maps_and_checkpoints_preserved=True,
  scope='Only full float frames never consumed by any retained service query, GCDF receipt, monitor, logged solver/freshness check or required checkpoint are removed. All original compressed task/state/event evidence remains. Native compressed blocks are copied byte-for-byte, not zipped elsewhere.',
  original_indices_retained=True,required_minimal_raw_deleted=False)
 save(receipt,result)
 for p in removed:p.unlink()
 print(tag,'unread map bytes removed',sum(r['original_bytes']-r['retained_bytes'] for r in reports),'kept',[(r['kept_frames'],r['total_frames']) for r in reports],flush=True)
 return result
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);p.add_argument('tags',nargs='+');a=p.parse_args()
 for tag in a.tags:run(a.workspace,tag)

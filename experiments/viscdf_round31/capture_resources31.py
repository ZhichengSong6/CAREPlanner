"""Freeze administrative disk measurements; no launch, deletion or quota reset."""
import argparse,gzip,subprocess
from common31 import *

def storage():
    facts=json.loads((OUT/'P6/formal_facts.json').read_text());paths=[];owners={}
    def add(tag,kind,path):
        p=Path(path)
        if p.exists()and str(p)not in owners:paths.append(p);owners[str(p)]=(tag,kind)
    for group in facts['groups'].values():
        for row in group['rows']:
            tag=row['tag'];prepared=json.loads((OUT/'windows'/tag/'prepared.json').read_text());private=Path(prepared['folder'])
            assert private==ROOT/'.runtime_tmp'/tag
            assert private.is_dir()
            add(tag,'private',private);add(tag,'window_metadata',OUT/'windows'/tag)
            for name in('windows/timing','VisCDF_online','CF','current_retention'):
                add(tag,'other_retained',OUT/name/tag)
            for name in('RH','qualification','failure_causes','compression29','F1/closed_reviews','checks'):
                for p in(OUT/name).glob('*'):
                    if p.is_file()and(p.name==tag or p.name.startswith(tag+'.')or p.name.startswith(tag+'_')or('_'+tag)in p.name):add(tag,'other_retained',p)
    r=subprocess.run(['du','-sx','-B1','--null','--files0-from=-'],input=('\0'.join(map(str,paths))+'\0').encode(),capture_output=True,check=True)
    rows={}
    for line in r.stdout.split(b'\0'):
        if not line:continue
        size,path=line.split(b'\t',1);tag,kind=owners[path.decode()];row=rows.setdefault(tag,dict(tag=tag));key=kind+'_allocated_bytes';row[key]=row.get(key,0)+int(size)
    assert len(rows)==38
    total=sum(sum(v for k,v in row.items()if k.endswith('_allocated_bytes'))for row in rows.values())
    value=dict(wall_ns=time.time_ns(),rows=list(rows.values()),formal_windows=len(rows),mean_additional_private_and_metadata_allocated_bytes=total/len(rows),mean_additional_retained_per_window_bytes=total/len(rows),allocated_bytes=total,scope='Read-only du -sx -B1 across closed formal runtime mirrors, remaining window metadata/timing, optical/CF retention and per-window administrative receipts. Symlink targets/shared inodes charged once. Core/audit packet sizes measured separately; shared study indices/fixed scenes already belong to current usage. Not a model/runtime benchmark.',all_hardlink_maintenance_transactions_restored=True,source_sha256=sha(__file__))
    save(OUT/'P9/storage_snapshot.json',value);print('STORAGE_SNAPSHOT',total/1e9,'GB',total/len(rows)/1e6,'MB/window',flush=True)
    return value

def end():
    joined=json.loads((OUT/'P9/jobs_joined.json').read_text());assert joined['all_upstream_research_and_postprocessing_joined']
    begin=json.loads((OUT/'bootstrap31.json').read_text())['wall_ns'];cutoff=time.time_ns();journal=STUDY/'viscdf_round23/disk_v2/every_2s.jsonl';target=OUT/'P9/disk_samples_round31.jsonl.gz'
    n=0;peak=None;first=last=None;gaps=[];scan_age=[];prefix=hashlib.sha256();prefix_bytes=0
    with journal.open('rb')as source,target.open('wb')as raw,gzip.GzipFile(filename='',fileobj=raw,mode='wb',mtime=0)as out:
        for line in source:
            row=json.loads(line)
            if row['wall_ns']>cutoff:break
            prefix.update(line);prefix_bytes+=len(line)
            if row['wall_ns']<begin:continue
            reduced={k:row.get(k)for k in('wall_ns','project_upper_bytes','record_gap_s','whole_scan_age_s','watch_tag','pause_starts')}
            out.write((json.dumps(reduced,separators=(',',':'))+'\n').encode());n+=1
            first=first or reduced;last=reduced
            if row.get('project_upper_bytes')is not None and(peak is None or row['project_upper_bytes']>peak['project_upper_bytes']):peak=reduced
            gaps.append(row['record_gap_s'])
            if row.get('whole_scan_age_s')is not None:scan_age.append(row['whole_scan_age_s'])
    assert n and peak
    live=json.loads((STUDY/'viscdf_round23/disk_v2/live.json').read_text())
    value=dict(wall_ns=cutoff,round_start_wall_ns=begin,samples=n,initial=first,last=last,peak=peak,max_heartbeat_gap_s=max(gaps),heartbeat_gaps_over4s=sum(v>4 for v in gaps),max_completed_whole_scan_age_s=max(scan_age),project_upper_bytes=live['project_upper_bytes'],monitor_sample_wall_ns=live['wall_ns'],end_launch_reserve_pass=live['project_upper_bytes']+14e9<=100e9,sample_archive=str(target),sample_archive_sha256=sha(target),source_journal=str(journal),source_prefix_bytes=prefix_bytes,source_prefix_sha256=prefix.hexdigest(),resident_monitor_left_running=True,all_upstream_research_joined=True,scope='Administrative end snapshot after upstream research joins, before final paper reconstruction. Permanent monitor is intentionally retained; no pre-start threshold is relaxed.',source_sha256=sha(__file__))
    save(OUT/'P9/resource_snapshot.json',value);print('ROUND31_RESOURCE_END',live['project_upper_bytes']/1e9,'GB','heartbeat_max',max(gaps),flush=True);return value
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--end',action='store_true');a=p.parse_args();end()if a.end else storage()

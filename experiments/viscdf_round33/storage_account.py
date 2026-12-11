"""Attribute measurable Round32 allocation and separately retain the unexplained balance."""
import collections
import json
import os
import stat
import time

from common33 import OUT, R32, ROOT, STUDY, read, save

MON=STUDY/'viscdf_round23/disk_v2'


def monitored_segment(file,begin,end):
    # Deployment monitor is append-only; only the relevant recent bytes are read.
    with file.open('rb') as stream:
        size=stream.seek(0,2)
        stream.seek(max(0,size-85_000_000))
        if size>85_000_000:
            stream.readline()
        for line in stream:
            try:
                row=json.loads(line)
            except json.JSONDecodeError:
                continue
            stamp=row.get('wall_ns',row.get('completed_wall_ns',0))
            if begin<=stamp<=end:
                yield row


def run():
    start=read(R32/'DK/images_completed.json')['wall_ns']
    event=read(R32/'DR/F2_4_disk_stop.json')
    end=event['wall_ns']
    initial=read(OUT/'DK/initial_inventory.json')
    r33_start=initial['timestamp_ns']
    sources=read(R32/'PKG/v5/round32_incremental.json')
    tags=set(row['tag'] for rows in sources['groups'].values() for row in rows)
    tags.add(event['tag'])
    tags.update(p.parent.name for p in (R32/'windows').glob('*/smoke_result.json'))
    roots={
      '窗口原始数据':[R32/'windows', R32/'contacts'],
      '核心包':[R32/'paper_windows'],
      '审计':[R32/x for x in ('decision_audit','smoke_retention','VisCDF_online','HOST','PREFLT',
                                'SMOKE','qualification','enrollments')],
      '构建镜像':[ROOT/'.runtime_tmp/viscdf_round32/shared_images'],
      'CUBE 中间数据':[R32/'CUBE', ROOT/'.runtime_tmp/viscdf_round32/CUBE'],
      '论文包 v5':[R32/'PKG/v5'],
      '窗口私有副本':[ROOT/'.runtime_tmp'/tag for tag in sorted(tags)],
    }
    known=set()
    counts={}
    for group,paths in roots.items():
        records=collections.Counter()
        for root in paths:
            for parent,dirs,files in os.walk(root,followlinks=False):
                for name in files:
                    path=os.path.join(parent,name)
                    try:
                        s=os.lstat(path)
                    except FileNotFoundError:
                        continue
                    key=(s.st_dev,s.st_ino)
                    if not stat.S_ISREG(s.st_mode) or key in known:
                        continue
                    if s.st_mtime_ns>=start:
                        known.add(key)
                        category='日志' if name.endswith(('.log','.log.zst')) else (
                            '缓存' if '__pycache__' in parent or name.endswith('.pyc') else group)
                        records[category]+=s.st_blocks*512
        for name,amount in records.items():
            counts[name]=counts.get(name,0)+amount
    watched=event['disk']
    stop_scans=list(monitored_segment(MON/'every_2s.jsonl',end-900_000_000_000,end))
    good=[r for r in stop_scans if r.get('project_upper_bytes') is not None]
    before=[r for r in good if r.get('watch_tag')!=event['tag']]
    tagged=[r for r in good if r.get('watch_tag')==event['tag']]
    previous=next(iter(tagged),before[-1] if before else None)
    quick=[r for r in monitored_segment(MON/'quick_scans.jsonl',end-90_000_000_000,end)
              if r.get('tag')==event['tag']]
    latest={k:v for k,v in (quick[-1].get('root_bytes',{}).items() if quick else ())
                    if event['tag'] in k}
    historical_growth=initial['round32_reference_growth_bytes']
    amount=sum(counts.values())
    after_disk=read(MON/'live.json')
    heartbeat=list(monitored_segment(MON/'every_2s.jsonl',r33_start,after_disk['wall_ns']))
    values=[r['project_upper_bytes'] for r in heartbeat if r['project_upper_bytes'] is not None]
    save(OUT/'DK/storage_account.json',dict(baseline_event_ns=start,allocation_after_event_categories=counts,
        allocated_total_identified=amount,reported_round32_growth=historical_growth,
        historical_growth_mean_per_valid_window=historical_growth/66,
        unexplained_net_balance=historical_growth-amount,
        count_definition='Unique currently allocated regular files written after Round32 image consolidation. No exact per-category baseline existed at 70.80 GB. The residual is not assigned to a guessed bucket.',
        prearm_upper_previous_bytes=None if previous is None else previous['project_upper_bytes'],
        prearm_upper_abort_bytes=watched['project_upper_bytes'],quick_known_roots_at_abort=latest,
        key_large_files=initial['large_private_attempt_files'],transient_still_allocated=True,
        round33_monitor=dict(samples=len(heartbeat),peak_upper_bytes=max(values,default=None),
             max_gap_s=max((r['record_gap_s'] for r in heartbeat),default=None),
             start_upper_bytes=initial['monitor_before']['project_upper_bytes'],
             sampled_upper_bytes=after_disk['project_upper_bytes'],final_sample_ns=after_disk['wall_ns'],
             reserve_satisfied=after_disk['project_upper_bytes']+14_000_000_000<=100_000_000_000),
        completed_ns=time.time_ns()))
    print('STORAGE_ACCOUNT',amount,len(heartbeat),flush=True)


if __name__=='__main__':
    run()

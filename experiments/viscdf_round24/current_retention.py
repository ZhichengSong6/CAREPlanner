"""Prepare and actually replay each current numerical retention set.

Retirement is a separate explicit action, only for reached/safe/LOG-qualified
windows. Omitted original bag topics/container are irrecoverable if retired.
Every float map, physical frame, D3/D4, sensor journal and emitter record survives.
"""
import argparse,hashlib,importlib.util,io,json,os,shutil,struct,sys,time,zipfile,zlib
import numpy as np
from round24_common import *

TOPICS=['/clock','/care_arm/joint_states','/care_arm/arm_group_velocity_controller/command_stamped','/care_planner/committed_trajectory']

def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def prepare(tag):
    import rosbag
    folder=OUT/'windows'/tag;packet=OUT/'current_retention'/tag;packet.mkdir(parents=True,exist_ok=True)
    result=json.loads((folder/'result.json').read_text());archive=folder/'native_original.zip'
    shutil.copy2(result['native_summary_path'],packet/'native_case_summary.json')
    raw_text=Path(result['raw_run_directory']);save(packet/'existing_text_sources.json',[dict(file=str(f),sha256=sha(f),bytes=f.stat().st_size) for f in raw_text.rglob('*') if f.is_file() and f.suffix in ('.csv','.json','.jsonl','.log')]+[dict(file=result['native_summary_path'],sha256=sha(result['native_summary_path']),bytes=Path(result['native_summary_path']).stat().st_size)])
    if not result['reached'] or not result['safety_pass'] or not json.loads((folder/'record_qualification.json').read_text())['qualified']:raise RuntimeError('Anomalous window keeps its complete minimum raw set')
    if (packet/'prepared.json').exists():return
    temporary=TMP/(tag+'.retention.bag')
    with zipfile.ZipFile(archive) as z:
        member=next(n for n in z.namelist() if n.endswith('geometry_observations.bag'))
        if not temporary.exists():
            with z.open(member) as a,temporary.open('xb') as b:shutil.copyfileobj(a,b,4<<20)
    if sha(temporary)!=result['actual_grid_source_sha256']:raise RuntimeError('Exact bag source hash differs')
    from window_score import native_grids
    grids=native_grids(temporary)
    np.savez_compressed(packet/'native_grids.npz',stamps=np.asarray([r[0] for r in grids],np.int64),receipts=np.asarray([r[1] for r in grids],np.int64),states=np.stack([r[2] for r in grids]),versions=np.asarray([r[3] for r in grids],np.uint64))
    codec=zlib.compressobj(6);h=hashlib.sha256();counts={};commits=[]
    with rosbag.Bag(str(temporary)) as bag,(packet/'causal_messages.zlib').open('xb') as dest:
        for topic,msg,t in bag.read_messages(topics=TOPICS):
            b=io.BytesIO();msg.serialize(b);body=b.getvalue();meta=dict(topic=topic,type=msg._type,md5=msg._md5sum,receipt_ns=t.to_nsec());wire=json.dumps(meta,separators=(',',':')).encode();frame=struct.pack('<II',len(wire),len(body))+wire+body
            dest.write(codec.compress(frame));h.update(frame);counts[topic]=counts.get(topic,0)+1
            if topic==TOPICS[-1]:commits.append(dict(stamp_ns=msg.header.stamp.to_nsec(),transport_header_sequence=msg.header.seq,receipt_ns=t.to_nsec(),serialized_sha256=hashlib.sha256(body).hexdigest()))
        dest.write(codec.flush())
    # Independent framing decode, deserialization and CF array reconstruction.
    from retained_packets import packets
    from sensor_msgs.msg import JointState
    q=[];commands=[];check=hashlib.sha256();decoded={}
    for meta,body in packets(packet/'causal_messages.zlib'):
        decoded[meta['topic']]=decoded.get(meta['topic'],0)+1;wire=json.dumps(meta,separators=(',',':')).encode();check.update(struct.pack('<II',len(wire),len(body))+wire+body)
        if meta['topic'] not in TOPICS[1:3]:continue
        msg=JointState();msg.deserialize(body);order=[msg.name.index(j) for j in JOINTS];v=[msg.velocity[j] for j in order]
        if meta['topic']==TOPICS[1]:q.append([msg.header.stamp.to_nsec(),*[msg.position[j] for j in order],*v])
        else:commands.append([msg.header.stamp.to_nsec(),*v])
    arrays=dict(joint=np.asarray(q,float),commands=np.asarray(commands,float),grids=np.stack([g[2] for g in grids]),grid_stamp_ns=np.asarray([g[0] for g in grids],np.int64))
    comparisons={}
    with np.load(OUT/'CF'/tag/'bag_inputs.npz') as old:
        for key,value in arrays.items():comparisons[key]=value.shape==old[key].shape and value.dtype==old[key].dtype and value.tobytes()==old[key].tobytes()
    if check.hexdigest()!=h.hexdigest() or decoded!=counts or not all(comparisons.values()):raise RuntimeError('Retained message/CF roundtrip differs')
    np.savez_compressed(packet/'decoded_cf_inputs.npz',**arrays);save(packet/'commits.json',commits)
    text=packet/'native_text.zip';members=[]
    with zipfile.ZipFile(archive) as z,zipfile.ZipFile(text,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as out:
        for name in z.namelist():
            if name.endswith('.bag'):continue
            b=z.read(name);out.writestr(name,b);members.append(dict(member=name,sha256=hashlib.sha256(b).hexdigest()))
    with zipfile.ZipFile(text) as z:
        if any(hashlib.sha256(z.read(r['member'])).hexdigest()!=r['sha256'] for r in members):raise RuntimeError('Native text differs')
    save(packet/'native_text_members.json',members)
    row=dict(tag=tag,source_archive=str(archive),source_archive_sha256=sha(archive),source_bag_sha256=sha(temporary),retained_stream_sha256=sha(packet/'causal_messages.zlib'),counts=counts,CF_input_arrays_bitwise=comparisons,all_native_text_members_retained=True,unique_information_retired=False)
    save(packet/'prepared.json',row)
    if sha(temporary)!=row['source_bag_sha256']:raise RuntimeError('Temporary original changed')
    temporary.unlink();print('Current retention prepared',tag,flush=True)

def canonical(x):
    if isinstance(x,dict):return {k:canonical(v) for k,v in x.items() if k not in ('file','native_summary_path','raw_run_directory','query_files')}
    if isinstance(x,list):return [canonical(v) for v in x]
    return x

def replay(tag):
    packet=OUT/'current_retention'/tag;identity=json.loads((packet/'prepared.json').read_text());source=OUT/'windows'/tag;root=OUT/'current_replay';folder=root/'windows'/tag;folder.mkdir(parents=True,exist_ok=True)
    excluded={'result.json','physical_distances.npz','producer_proof.json','S6.json','map_receipt_join.json','signoff_snapshot_join.json','record_qualification.json','minimum_raw_manifest.json','native_original.zip'}
    for p in source.iterdir():
        if p.name in excluded:continue
        dest=folder/p.name
        if not dest.exists():dest.symlink_to(p,target_is_directory=p.is_dir())
    timing=root/'windows/timing'
    if not timing.exists():timing.symlink_to(OUT/'windows/timing',target_is_directory=True)
    expected=json.loads((source/'result.json').read_text());scorer=module('_current_retained_score',Path(__file__).with_name('window_score.py'));scorer.OUT=root
    with np.load(packet/'native_grids.npz') as z:grids=[(int(t),int(r),s.copy(),int(v)) for t,r,s,v in zip(z['stamps'],z['receipts'],z['states'],z['versions'])]
    scorer.native_grids=lambda _:grids;old_sha=scorer.sha;scorer.sha=lambda p:identity['source_bag_sha256'] if Path(p).name=='geometry_observations.bag' else old_sha(p)
    got=scorer.score(tag)
    optics=module('_current_retained_optics',Path(__file__).with_name('online_viscdf_audit.py'));optics.OUT=root;optics.run(tag)
    d4=json.loads((root/'VisCDF_online'/tag/'D4.json').read_text());old_d4=json.loads((OUT/'VisCDF_online'/tag/'D4.json').read_text());d3=json.loads((root/'VisCDF_online'/tag/'D3.json').read_text());old_d3=json.loads((OUT/'VisCDF_online'/tag/'D3.json').read_text())
    receipts=module('_current_retained_receipts',Path(__file__).with_name('rehearsal_qualification.py'));receipts.OUT=root;joined=receipts.map_receipts(tag)
    selected3=[r['selected_then_seen_3s'] for r in d4['rows']]
    def count(key,value):return sum(v is value for r in selected3 for v in (r[key] or []))
    got.update(observation_count=d4['selections'],observation_arrivals=d4['arrivals'],observation_hits=sum(r.get('pose_hit')is True for r in d4['rows']),selected_then_seen_any=count('any_sensor',True),selected_then_seen_sensor=count('selected_sensor',True),selected_then_seen_any_censored=count('any_sensor',None),selected_then_seen_sensor_censored=count('selected_sensor',None),map_receipts_pass=joined['passed'],D4_all_arrivals_complete=d4['all_arrivals_have_O2_O3_O4'])
    controls=json.loads((folder/'effective_controls.json').read_text())
    if got['stack']in('F0L','AV-N','AV-A'):
        if any(controls[k]!='false' for k in ('CARE_BRAKE_AWARE_SIGNOFF','CARE_BRAKE_AWARE_MONITOR')):raise RuntimeError('Unexpected safety mode')
        got.update(S1_rejections=0,monitor_brakes=0,monitor_mean_recovery_s=0.,monitor_recovery_scope='Monitor explicitly disabled; no events',signoff_timing_scope='Native F0 evaluator, not TB2-S')
    else:
        from p3_window_evidence import apply
        apply(folder,got,controls)
    save(folder/'result.json',got)
    cfroot=root/'CF'/tag;cfroot.mkdir(parents=True,exist_ok=True)
    target=cfroot/'bag_inputs.npz'
    if not target.exists():target.symlink_to(packet/'decoded_cf_inputs.npz')
    cf=module('_current_retained_CF',Path(__file__).with_name('cf_current_window.py'));cf.OUT=root;cf.run(tag)
    got=json.loads((folder/'result.json').read_text());oldcf=json.loads((OUT/'CF'/tag/'result.json').read_text());newcf=json.loads((root/'CF'/tag/'result.json').read_text())
    columns={k:canonical(got[k])==canonical(expected[k]) for k in got if got[k]is not None}
    proof=dict(tag=tag,passed=all(columns.values()) and canonical(d4)==canonical(old_d4) and canonical(d3)==canonical(old_d3) and canonical(newcf)==canonical(oldcf),columns=columns,D3_identical=canonical(d3)==canonical(old_d3),D4_identical=canonical(d4)==canonical(old_d4),CF_M_identical=canonical(newcf)==canonical(oldcf),prepared_sha256=sha(packet/'prepared.json'))
    save(packet/'replay.json',proof);print('Current retention replay',tag,proof['passed'],[k for k,v in columns.items() if not v],flush=True)
    if not proof['passed']:raise RuntimeError('Retention mismatch; nothing may be retired')

def retire(tag):
    folder=OUT/'windows'/tag;packet=OUT/'current_retention'/tag;proof=json.loads((packet/'replay.json').read_text());identity=json.loads((packet/'prepared.json').read_text());result=json.loads((folder/'result.json').read_text())
    if not proof['passed'] or not result['reached'] or not result['safety_pass'] or not json.loads((folder/'record_qualification.json').read_text())['qualified']:raise RuntimeError('Retirement gate failed')
    p=folder/'native_original.zip'
    if sha(p)!=identity['source_archive_sha256']:raise RuntimeError('Original archive changed')
    st=p.stat();private=Path(json.loads((folder/'prepared.json').read_text())['folder']);aliases=[p]+[q for q in private.rglob('*.zip') if q.stat().st_ino==st.st_ino and q.stat().st_dev==st.st_dev]
    if len(aliases)!=st.st_nlink or any(sha(q)!=identity['source_archive_sha256'] for q in aliases):raise RuntimeError('Unaccounted original aliases')
    files=[]
    for root in (folder,packet,OUT/'VisCDF_online'/tag,OUT/'CF'/tag):
        for f in root.rglob('*'):
            if f.is_file() and not f.is_symlink() and f!=p:files.append(dict(file=str(f),sha256=sha(f),bytes=f.stat().st_size))
    files+=json.loads((packet/'existing_text_sources.json').read_text())
    row=dict(tag=tag,paths=[str(q) for q in aliases],original_sha256=identity['source_archive_sha256'],unique_bytes=st.st_size,replay_sha256=sha(packet/'replay.json'),retained=files,irreversible=True,omission='Unretained bag topics and original ZIP/bag container cannot be reconstructed. Numeric maps/physics/CF/D3/D4/native sensor journal/emitter records and every original non-bag ZIP member are retained.',user_authorization='Round24 section6 per-window verified numerical retention sets, reached normal windows only')
    save(packet/'retirement_before.json',row)
    for q in aliases:q.unlink()
    row['completed_wall_ns']=time.time_ns();save(packet/'retired.json',row);print('Current normal window ZIP retired',tag,'GB',st.st_size/1e9,flush=True)

if __name__=='__main__':
    sys.path.extend([str(WORKTREE/'experiments/viscdf_round23'),str(ROOT/'.worktrees/online-planner-612/scripts'),str(ROOT/'.worktrees/online-planner-612/experiments/online_handoff_612')])
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','replay','retire']);p.add_argument('tag');a=p.parse_args()
    with allocation('Current verified retention '+a.action):{'prepare':prepare,'replay':replay,'retire':retire}[a.action](a.tag)

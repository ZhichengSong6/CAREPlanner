"""Extract exact needed ROS messages, keeping originals until verified replay.

The packet stream retains topic, bag receipt ns, type and serialized ROS bytes.
It is not permission to delete any original archive.
"""
import hashlib,io,json,os,shutil,struct,sys,zipfile,zlib
from round24_common import *
sys.path.insert(0,str(WORKTREE/'experiments/viscdf_round23'))
from cf_tb1 import WINDOWS,NEW,XG

def run(tag):
    identity=json.loads((R23/'CF'/tag/'bag_inputs.json').read_text());archive=Path(identity['archive'])
    output=OUT/'retention_staging'/tag;output.mkdir(parents=True,exist_ok=True)
    if (output/'extraction.json').exists():
        row=json.loads((output/'extraction.json').read_text())
        if sha(output/'causal_messages.zlib')!=row['stream_sha256']:raise RuntimeError('Retained stream changed')
        print('Inputs retained',tag,flush=True);return
    live=json.loads((DISK/'live.json').read_text())
    if live['project_upper_bytes']+1_600_000_000>92_000_000_000:raise RuntimeError('Extraction paused before92GB')
    selected=[]
    if tag in NEW:selected=json.loads((R23/'VisCDF_online'/tag/'D4.json').read_text())['rows']
    intervals=[(r['selected']['ros_ns'],r['selected']['ros_ns']+3_000_000_000) for r in selected]
    temporary=TMP/(tag+'.input.bag')
    if not temporary.exists():
        with zipfile.ZipFile(archive) as z:
            member=next(n for n in z.namelist() if n.endswith('geometry_observations.bag'))
            with z.open(member) as a,temporary.open('xb') as b:shutil.copyfileobj(a,b,4<<20)
    if sha(temporary)!=identity['bag_member_sha256']:raise RuntimeError('Original bag member identity mismatch')
    import rosbag
    counts={};scanned={};commits=[];compress=zlib.compressobj(6);allhash=hashlib.sha256();serialized_bytes=0
    dest=output/'causal_messages.zlib.new'
    with rosbag.Bag(str(temporary)) as bag,dest.open('wb') as out:
        info=bag.get_type_and_topic_info().topics
        topics=[t for t in info if ((tag in NEW and t=='/care_planner/perception/valid_interval_tof_rays') or t in (
            '/care_planner/committed_trajectory','/care_planner/execution/tracker_velocity_desired',
            '/care_arm/arm_group_velocity_controller/command','/care_arm/arm_group_velocity_controller/command_stamped',
            '/care_arm/joint_states','/clock'))]
        for topic,msg,receipt in bag.read_messages(topics=topics):
            scanned[topic]=scanned.get(topic,0)+1
            if '/perception/' in topic and not any(a<=msg.header.stamp.to_nsec()<=b for a,b in intervals):continue
            stream=io.BytesIO();msg.serialize(stream);body=stream.getvalue()
            metadata=json.dumps(dict(topic=topic,type=msg._type,md5=msg._md5sum,receipt_ns=receipt.to_nsec()),separators=(',',':')).encode()
            frame=struct.pack('<II',len(metadata),len(body))+metadata+body
            allhash.update(frame);serialized_bytes+=len(frame);out.write(compress.compress(frame));counts[topic]=counts.get(topic,0)+1
            if topic=='/care_planner/committed_trajectory':
                commits.append(dict(receipt_ns=receipt.to_nsec(),stamp_ns=msg.header.stamp.to_nsec(),sequence=msg.header.seq,
                    joint_names=list(msg.joint_names),points=[dict(time_ns=p.time_from_start.to_nsec(),q=list(p.positions),v=list(p.velocities),a=list(p.accelerations)) for p in msg.points],
                    serialized_sha256=hashlib.sha256(body).hexdigest()))
        out.write(compress.flush());out.flush();os.fsync(out.fileno())
        expected={t:info[t].message_count for t in topics}
    if scanned!=expected:raise RuntimeError('Original bag topic counts do not match scanned source')
    # Decode every compressed byte independently and validate a streaming digest.
    decoder=zlib.decompressobj();check=hashlib.sha256();checkn=0
    with dest.open('rb') as file:
        for block in iter(lambda:file.read(1<<20),b''):
            raw=decoder.decompress(block);check.update(raw);checkn+=len(raw)
    raw=decoder.flush();check.update(raw);checkn+=len(raw)
    if not decoder.eof or checkn!=serialized_bytes or check.hexdigest()!=allhash.hexdigest():raise RuntimeError('Retention stream round trip failed')
    os.replace(dest,output/'causal_messages.zlib');save(output/'commits.json',commits)
    save(output/'extraction.json',dict(tag=tag,original_archive=str(archive),bag_member_sha256=identity['bag_member_sha256'],
        original_preserved=True,stream_sha256=sha(output/'causal_messages.zlib'),uncompressed_sha256=check.hexdigest(),
        uncompressed_bytes=checkn,compressed_bytes=(output/'causal_messages.zlib').stat().st_size,counts=counts,scanned_counts=scanned,ray_scope='Actual mapper valid_interval input within each old selected-target+[0,3]s; full raw unfiltered/duplicate topics are not copied',ray_intervals_ns=intervals,
        commits_sha256=sha(output/'commits.json'),roundtrip_verified=True,window_CF_replay_verified=False))
    if sha(temporary)!=identity['bag_member_sha256']:raise RuntimeError('Temporary duplicate changed')
    temporary.unlink();print('Extracted',tag,'commits',len(commits),'retained_MB',round((output/'causal_messages.zlib').stat().st_size/1e6,2),flush=True)

if __name__=='__main__':
    with allocation('Round24 causal retention extraction only; originals retained'):
        for tag in (sys.argv[1:] or WINDOWS+XG+NEW):run(tag)

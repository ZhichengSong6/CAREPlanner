"""Offline input extraction; producer logical stamps are distinct from bag receipt time."""
import io
import os
import hashlib
import json
from pathlib import Path
import struct
import zipfile
import numpy as np
from round23_common import OUT,OLD,STUDY,TMP,DISK,JOINTS,save,sha

class BinaryZipStream(io.BufferedReader):
    @property
    def mode(self):return 'rb'

def extract_bag_inputs(tag,archive):
    import rosbag
    folder=OUT/'CF'/tag;folder.mkdir(parents=True,exist_ok=True)
    if (folder/'bag_inputs.json').exists():
        cached=json.loads((folder/'bag_inputs.json').read_text())
        if sha(archive)!=cached['archive_sha256'] or sha(folder/'bag_inputs.npz')!=cached['raw_npz_sha256']:raise RuntimeError('CF recorded input cache changed')
        leftover=TMP/'CF_extract'/(tag+'.bag')
        if leftover.exists():
            if sha(leftover)!=cached['bag_member_sha256']:raise RuntimeError('Unverified temporary CF input is retained')
            leftover.unlink();save(folder/'temporary_duplicate_deleted.json',dict(sha256=cached['bag_member_sha256'],restorable_from_ZIP=str(archive),original_ZIP_retained=True))
        return
    commands=[];grids=[];versions=[];receipts=[];states=[];header_sequence=[]
    topics=['/care_arm/arm_group_velocity_controller/command_stamped','/care_arm/joint_states','/care_planner/diagnostics/tracking_evidence']
    temporary=TMP/'CF_extract'/(tag+'.bag');temporary.parent.mkdir(exist_ok=True)
    if temporary.exists():raise RuntimeError('Retained temporary input needs explicit verification before retry: '+str(temporary))
    with zipfile.ZipFile(archive) as z:
        name=next(n for n in z.namelist() if n.endswith('geometry_observations.bag'));member=z.getinfo(name)
        disk=json.loads((DISK/'live.json').read_text())
        if disk['project_upper_bytes']+member.file_size+1_000_000_000>100_000_000_000:raise RuntimeError('CF restore exceeds allocated project cap')
        hasher=hashlib.sha256();part=temporary.with_suffix('.restore_in_progress')
        with z.open(name) as source,part.open('wb') as target:
            while True:
                block=source.read(4*1024*1024)
                if not block:break
                hasher.update(block);target.write(block)
            target.flush();os.fsync(target.fileno())
        os.replace(part,temporary)
        member_sha=hasher.hexdigest()
        if sha(temporary)!=member_sha:raise RuntimeError('Restored CF bag differs from the exact ZIP member')
        save(folder/'temporary_restore.json',dict(archive=str(archive),member=name,member_bytes=member.file_size,
            member_crc32=member.CRC,sha256=member_sha,temporary=str(temporary),original_ZIP_unchanged=True))
    with rosbag.Bag(str(temporary)) as bag:
        info=bag.get_type_and_topic_info().topics
        counts={t:0 if t not in info else info[t].message_count for t in topics}
        if not counts[topics[0]]:raise RuntimeError(tag+':no producer-stamped legacy commands')
        for topic,msg,time in bag.read_messages(topics=topics):
            if topic in topics[:2]:
                order=[msg.name.index(j) for j in JOINTS]
                velocity=[msg.velocity[j] for j in order]
                if topic==topics[0]:
                    commands.append([msg.header.stamp.to_nsec(),*velocity]);receipts.append(time.to_nsec());header_sequence.append(msg.header.seq)
                else:states.append([msg.header.stamp.to_nsec(),*[msg.position[j] for j in order],*velocity])
            else:
                fields={f.name:f for f in msg.fields};f=fields['state']
                if (msg.height,msg.width,f.count)!=(38,38,23):raise RuntimeError('Unknown legacy grid')
                grid=np.ndarray((38,38,23),np.uint8,buffer=msg.data,offset=f.offset,strides=(msg.row_step,msg.point_step,1)).copy().reshape(-1)
                grids.append(grid);versions.append(msg.header.stamp.to_nsec())
    np.savez_compressed(folder/'bag_inputs.npz',commands=np.asarray(commands,float),command_receipt_ns=np.asarray(receipts,np.int64),
        command_sequence=np.asarray(header_sequence,np.int64),joint=np.asarray(states,float),grids=np.asarray(grids,np.uint8),grid_stamp_ns=np.asarray(versions,np.int64))
    with np.load(folder/'bag_inputs.npz') as checked:
        if len(checked['commands'])!=counts[topics[0]]:raise RuntimeError('CF command count differs from retained bag')
    if sha(temporary)!=member_sha:raise RuntimeError('CF temporary input changed before retirement')
    save(folder/'bag_inputs.json',dict(tag=tag,archive=str(archive),archive_sha256=sha(archive),topic_counts=counts,
        producer_stamps=True,bag_has_emission_monotonic_intervals=False,bag_member_sha256=member_sha,raw_npz_sha256=sha(folder/'bag_inputs.npz'),
        source='JointState command_stamped.header.stamp is set by the native100Hz limiter before its publication. Bag record time is retained separately and is never substituted as issuance time. These legacy records still do not establish full callback/wall-clock ordering.'))
    temporary.unlink()
    save(folder/'temporary_duplicate_deleted.json',dict(sha256=member_sha,restorable_from_ZIP=str(archive),member=name,original_ZIP_retained=True))
    print('CF extracted',tag,counts,flush=True)

def native_state(payload,at_ns):
    """Exactly publishTrackingGrid's .1s reader-age reserve, ground prior off.

    Callers must first verify bit equality against retained published grids
    at their own publication timestamps; this helper does not qualify itself.
    """
    if len(payload)!=57+33212*135 or struct.unpack_from('<I',payload)[0]!=1:raise RuntimeError('Unsupported CF float snapshot')
    resolution,x,y,z=struct.unpack_from('<dddd',payload,4);shape=struct.unpack_from('<iii',payload,36)
    if shape!=(38,38,23) or not np.allclose([resolution,x,y,z],[.05,-.95,-.95,0.],rtol=0,atol=1e-12):raise RuntimeError('Unexpected CF lattice')
    decay=struct.unpack_from('<d',payload,48)[0];prior=payload[56]
    def field(kind,offset):return np.ndarray((33212,),kind,buffer=payload,offset=57+offset,strides=(135,))
    seen=field('<f8',32);occupancy=field('<f4',28);bootstrap=field('<f4',16);test=field('<f4',20)
    age=at_ns*1e-9-seen;free=(bool(prior)&(bootstrap>.5))|(test>.5)|((seen>=0)&(age>=0)&(age<decay*np.log(2)-.1))
    return np.where(occupancy>.5,2,np.where(free,1,0)).astype(np.uint8)

if __name__=='__main__':
    import sys
    from exclusive_compute import allocation
    from round23_common import WINDOWS
    with allocation('offline CF recorded input extraction',parallel_offline=True):
        for tag in (sys.argv[1:] or WINDOWS+['c629exg014e'+str(i) for i in (1,2,3)]):
            archive=OUT/'windows'/tag/'native_original.zip'
            if not archive.exists():archive=(OLD/'windows'/tag/'native_original.zip') if tag in WINDOWS else STUDY/'612_round19/retained'/tag/'native_original.zip'
            extract_bag_inputs(tag,archive)

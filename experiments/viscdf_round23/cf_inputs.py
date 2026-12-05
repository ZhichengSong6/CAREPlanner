"""Offline input extraction; producer logical stamps are distinct from bag receipt time."""
import io
import json
from pathlib import Path
import struct
import zipfile
import numpy as np
from round23_common import OUT,OLD,STUDY,JOINTS,save,sha

class BinaryZipStream(io.BufferedReader):
    @property
    def mode(self):return 'rb'

def extract_legacy(tag,archive):
    import rosbag
    folder=OUT/'CF'/tag;folder.mkdir(parents=True,exist_ok=True)
    if (folder/'legacy_inputs.json').exists():return
    commands=[];grids=[];versions=[];receipts=[];states=[];header_sequence=[]
    topics=['/care_arm/arm_group_velocity_controller/command_stamped','/care_arm/joint_states','/care_planner/diagnostics/tracking_evidence']
    with zipfile.ZipFile(archive) as z:
        name=next(n for n in z.namelist() if n.endswith('geometry_observations.bag'))
        with BinaryZipStream(z.open(name)) as stream:
            with rosbag.Bag(stream) as bag:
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
    np.savez_compressed(folder/'legacy_inputs.npz',commands=np.asarray(commands,float),command_receipt_ns=np.asarray(receipts,np.int64),
        command_sequence=np.asarray(header_sequence,np.int64),joint=np.asarray(states,float),grids=np.asarray(grids,np.uint8),grid_stamp_ns=np.asarray(versions,np.int64))
    save(folder/'legacy_inputs.json',dict(tag=tag,archive=str(archive),archive_sha256=sha(archive),topic_counts=counts,
        producer_stamps=True,emission_monotonic_intervals_available=False,raw_npz_sha256=sha(folder/'legacy_inputs.npz'),
        source='JointState command_stamped.header.stamp is set by the native100Hz limiter before its publication. Bag record time is retained separately and is never substituted as issuance time. These legacy records still do not establish full callback/wall-clock ordering.'))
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
    with allocation('offline CF legacy source extraction'):
        for tag in (sys.argv[1:] or WINDOWS+['c629exg014e'+str(i) for i in (1,2,3)]):
            archive=(OLD/'windows'/tag/'native_original.zip') if tag in WINDOWS else STUDY/'612_round19/retained'/tag/'native_original.zip'
            extract_legacy(tag,archive)

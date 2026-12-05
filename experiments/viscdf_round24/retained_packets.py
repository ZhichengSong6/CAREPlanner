"""Decoder for exact serialized ROS frames in a reduced round24 retention set."""
import json,struct,zlib
from collections import Counter
from pathlib import Path
import numpy as np
from round24_common import *

class Inflate:
    def __init__(self,path):self.file=Path(path).open('rb');self.codec=zlib.decompressobj();self.data=b'';self.at=0;self.ended=False
    def read(self,n):
        while len(self.data)-self.at<n and not self.ended:
            chunk=self.file.read(1<<20)
            if chunk:self.data=self.data[self.at:]+self.codec.decompress(chunk);self.at=0
            else:
                self.data=self.data[self.at:]+self.codec.flush();self.at=0;self.ended=True
                if not self.codec.eof:raise RuntimeError('Truncated retained packet stream')
        output=self.data[self.at:self.at+n];self.at+=len(output)
        if self.at>4<<20:self.data=self.data[self.at:];self.at=0
        return output
    def close(self):self.file.close()

def packets(path):
    reader=Inflate(path)
    try:
        while True:
            head=reader.read(8)
            if not head:break
            if len(head)!=8:raise RuntimeError('Partial retained frame header')
            a,b=struct.unpack('<II',head)
            if a>1<<20 or b>64<<20:raise RuntimeError('Invalid retained frame length')
            metadata=reader.read(a);body=reader.read(b)
            if len(metadata)!=a or len(body)!=b:raise RuntimeError('Partial retained frame body')
            yield json.loads(metadata),body
    finally:reader.close()

def decode_cf(tag):
    from sensor_msgs.msg import JointState
    packet=OUT/'retention_staging'/tag;receipt=json.loads((packet/'extraction.json').read_text())
    if sha(packet/'causal_messages.zlib')!=receipt['stream_sha256']:raise RuntimeError('Retained stream SHA changed')
    commands=[];joint=[];seq=[];times=[];counts=Counter()
    for meta,body in packets(packet/'causal_messages.zlib'):
        counts[meta['topic']]+=1
        if meta['topic'] not in ('/care_arm/joint_states','/care_arm/arm_group_velocity_controller/command_stamped'):continue
        msg=JointState();msg.deserialize(body);order=[msg.name.index(j) for j in JOINTS];velocity=[msg.velocity[j] for j in order]
        if meta['topic'].endswith('command_stamped'):
            commands.append([msg.header.stamp.to_nsec(),*velocity]);seq.append(msg.header.seq);times.append(meta['receipt_ns'])
        else:joint.append([msg.header.stamp.to_nsec(),*[msg.position[j] for j in order],*velocity])
    if dict(counts)!=receipt['counts']:raise RuntimeError('Retained decoded topic count mismatch')
    with np.load(packet/'native_grids.npz') as z:
        arrays=dict(commands=np.asarray(commands,float),joint=np.asarray(joint,float),command_sequence=np.asarray(seq,np.int64),
            command_receipt_ns=np.asarray(times,np.int64),grids=z['states'].copy(),grid_stamp_ns=z['stamps'].copy())
    comparisons={}
    with np.load(R23/'CF'/tag/'bag_inputs.npz') as previous:
        for key,value in arrays.items():
            original=previous[key]
            if key in ('grids','grid_stamp_ns'):original=original[np.argsort(previous['grid_stamp_ns'],kind='stable')]
            comparisons[key]=bool(value.shape==original.shape and value.dtype==original.dtype and value.tobytes()==original.tobytes())
    np.savez_compressed(packet/'decoded_cf_inputs.npz',**arrays)
    result=dict(tag=tag,passed=all(comparisons.values()),bitwise_arrays=comparisons,counts=dict(counts),
        source_stream_sha256=receipt['stream_sha256'],decoded_sha256=sha(packet/'decoded_cf_inputs.npz'),original_ZIP_preserved=True)
    save(packet/'packet_replay.json',result);print('Packet CF replay',tag,result['passed'],flush=True)
    if not result['passed']:raise RuntimeError('CF arrays differ after retained decoding')

if __name__=='__main__':
    import sys
    sys.path.insert(0,str(WORKTREE/'experiments/viscdf_round23'))
    from cf_tb1 import NEW
    with allocation('Retained causal CF input bitwise replay'):
        for tag in (sys.argv[1:] or NEW):decode_cf(tag)

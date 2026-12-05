"""Trusted limiter output under the EXISTING stop-file critical section.

No independent decision or stop reset. A fresh sidecar belongs to one latch.
The stock output boundary can discard queued nominal ROS messages and still
forward exactly the100Hz limiter's braking output.
"""
import math
import os
import struct

MAGIC=0x544231434D443031
WIRE=struct.Struct('<8Q7d')

class BrakeChannel:
    def __init__(self,latch_path):
        self.fd=os.open(str(latch_path)+'.limiter.bin',os.O_RDWR|os.O_CREAT,0o600)
        self.sequence=0

    def publish(self,guard,sim_ns,velocity):
        if guard is None:raise RuntimeError('Trusted brake channel requires the held stop guard')
        if len(velocity)!=7 or not all(math.isfinite(v) for v in velocity):raise RuntimeError('Invalid trusted limiter command')
        self.sequence+=1
        packet=WIRE.pack(MAGIC,1,self.sequence,int(sim_ns),2 if guard.latched else 1,
            os.getpid(),int(guard.words[5]) if guard.latched else 0,0,*velocity)
        if os.pwrite(self.fd,packet,0)!=len(packet):raise RuntimeError('Trusted limiter command write failed')

    def close(self):
        if self.fd is not None:os.close(self.fd);self.fd=None

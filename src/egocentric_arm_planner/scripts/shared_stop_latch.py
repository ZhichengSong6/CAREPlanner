"""Python endpoint of the shared C++/Python stop file. No reset operation."""
import contextlib
import fcntl
import math
import os
import struct
import threading
import time

MAGIC=0x4341524553545031
WORDS=struct.Struct('<26Q')
EVENT=struct.Struct('<8Q7d')
NOMINAL,BRAKE,HOLD,SUPPRESSED,TRIP=range(1,6)


def create(path):
    """Launcher/bench enrollment only; refuse to replace an existing latch."""
    fd=os.open(str(path),os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    try:os.write(fd,WORDS.pack(MAGIC,1,*([0]*24)))
    finally:os.close(fd)


class SharedStopLatch:
    def __init__(self,path=None,force=False):
        self.enabled=bool(force or os.environ.get('CARE_STOP_OUTPUT_LATCH')=='true')
        self.lock=threading.Lock();self.fd=self.trace=None
        if self.enabled:
            path=str(path or os.environ.get('CARE_STOP_LATCH_FILE',''))
            if not path:raise RuntimeError('Enabled stop latch needs an enrolled file')
            self.fd=os.open(path,os.O_RDWR)
            self.trace=os.open(path+'.events.bin',os.O_WRONLY|os.O_APPEND|os.O_CREAT,0o600)

    def close(self):
        if self.fd is not None:os.close(self.fd);self.fd=None
        if self.trace is not None:os.close(self.trace);self.trace=None

    @contextlib.contextmanager
    def guard(self):
        if not self.enabled:
            yield None;return
        with self.lock:
            fcntl.flock(self.fd,fcntl.LOCK_EX)
            try:
                data=os.pread(self.fd,WORDS.size,0)
                if len(data)!=WORDS.size or WORDS.unpack(data)[:2]!=(MAGIC,1):
                    words=[MAGIC,1,1]+[0]*23;words[24]=1
                else:words=list(WORDS.unpack(data))
                yield Guard(self,words)
            finally:fcntl.flock(self.fd,fcntl.LOCK_UN)


class Guard:
    def __init__(self,owner,words):self.owner,self.words=owner,words
    @property
    def latched(self):return bool(self.words[2])
    def persist(self):
        if os.pwrite(self.owner.fd,WORDS.pack(*self.words),0)!=WORDS.size:raise RuntimeError('Stop write failed')
    def trip_if_below(self,predicted,h,sim_ns,owner):
        decision=time.monotonic_ns()
        negative=not math.isfinite(predicted) or not math.isfinite(h) or predicted<h
        if negative and not self.latched:
            self.words[2:7]=[1,int(owner),decision,0,int(sim_ns)];self.persist()
            self.words[5]=time.monotonic_ns();self.persist();self.record(0,TRIP,sim_ns)
        return negative
    def record(self,stage,kind,sim_ns,velocity=(0.,)*7):
        now=time.monotonic_ns()
        if self.latched and kind==NOMINAL:
            self.words[24]+=1
            self.words[25]=sim_ns
        if self.latched and kind in (BRAKE,HOLD) and stage<8 and not self.words[8+stage]:
            self.words[8+stage]=now;self.words[16+stage]=int(sim_ns)
        self.words[7]+=1;self.persist()
        data=EVENT.pack(self.words[7],now,int(sim_ns),int(stage),int(kind),self.words[2],self.words[3],self.words[5],*velocity)
        if os.write(self.owner.trace,data)!=len(data):raise RuntimeError('Stop event write failed')

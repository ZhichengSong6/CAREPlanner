"""Lossless field-byte shuffle + XOR delta for exact consumed float maps."""
import struct,zlib
import numpy as np
from round26_common import *
MAGIC=b'R29MAPSHUFFLE1\n'
HEADER=struct.Struct('<QQq')
PREFIX=57
WIDTH=135
COUNT=33212

def shuffle(raw):
    if len(raw)!=PREFIX+WIDTH*COUNT:raise RuntimeError('Unknown full float-map schema; never truncate')
    return raw[:PREFIX]+np.frombuffer(raw,np.uint8,offset=PREFIX).reshape(COUNT,WIDTH).T.copy().tobytes()

def unshuffle(value):
    return value[:PREFIX]+np.frombuffer(value,np.uint8,offset=PREFIX).reshape(WIDTH,COUNT).T.copy().tobytes()

def encode(source_rows,container,target):
    from snapshot_decoder import blob
    previous=None;rows=[]
    with Path(target).open('wb')as f:
        f.write(MAGIC)
        for number,r in enumerate(source_rows):
            raw=blob(str(container),int(r['offset']),r['sha256']);permuted=shuffle(raw)
            base=number-1 if number%16 else -1
            delta=permuted if base<0 else np.bitwise_xor(np.frombuffer(permuted,np.uint8),np.frombuffer(previous,np.uint8)).tobytes()
            packed=zlib.compress(delta,6);offset=f.tell();f.write(HEADER.pack(len(raw),len(packed),base));f.write(packed)
            rows.append(dict(r,offset=offset,base_frame=base));previous=permuted
    verified=0
    for raw,r in decode(target,rows):
        if hashlib.sha256(raw).hexdigest()!=r['sha256']:raise RuntimeError('Map codec SHA verification failed')
        verified+=1
    if verified!=len(rows):raise RuntimeError('Map frame count mismatch')
    return rows

def decode(target,rows):
    previous=None
    with Path(target).open('rb')as f:
        if f.read(len(MAGIC))!=MAGIC:raise RuntimeError('Map codec magic differs')
        for number,r in enumerate(rows):
            f.seek(r['offset']);raw_n,packed_n,base=HEADER.unpack(f.read(HEADER.size));value=zlib.decompress(f.read(packed_n))
            if base>=0:
                if base!=number-1 or previous is None:raise RuntimeError('Map delta base differs')
                value=np.bitwise_xor(np.frombuffer(value,np.uint8),np.frombuffer(previous,np.uint8)).tobytes()
            if len(value)!=raw_n:raise RuntimeError('Map payload size differs')
            raw=unshuffle(value);previous=value;yield raw,r

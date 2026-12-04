"""Exact capture of duplicated CQ01 payloads and finite output bit patterns."""
import json
import os
from pathlib import Path
import struct
import sys
import time
import numpy as np
from common import WORKTREE, OUT, TMP, save, sha
sys.path.insert(0,str(WORKTREE/'src/care_collision_cdf/scripts'))
from cdf_input_audit import InputAudit

def run():
    folder=TMP/('payload_selftest_'+str(time.time_ns()));folder.mkdir()
    att=folder/'attestation.json';save(att,dict(test_fixture=True))
    expected=[]
    for flag in ('false','true'):
        dest=folder/flag;dest.mkdir()
        os.environ['CARE_MODEL_PAYLOAD_AUDIT_LOG']=flag;os.environ['CARE_MODEL_PAYLOAD_AUDIT_DIR']=str(dest)
        audit=InputAudit(dest/'domain.jsonl',att)
        for count in (1,3,3):
            x=np.arange(count*10,dtype='<f4').reshape(count,10)/123.
            # Include signed zero; capture must preserve its bit pattern.
            x[0,0]=-0.;payload=x.tobytes();distance=np.arange(count,dtype='<f4')-.1
            gradient=np.arange(count*7,dtype='<f4').reshape(count,7)
            audit.begin(x,payload);audit.finish(distance,gradient,count,0.,0.)
            if flag=='true':expected.append((payload,distance.tobytes()+gradient.tobytes(),count))
        audit.close()
        if flag=='false' and list(dest.glob('*.bin')):raise RuntimeError('Disabled payload capture created a file')
    records={}
    for kind in ('inputs','outputs'):
        file=next((folder/'true').glob(kind+'_*.bin'));raw=file.read_bytes();offset=0;rows=[]
        while offset<len(raw):
            seq,mono,count,size=struct.unpack_from('<4Q',raw,offset);offset+=32
            data=raw[offset:offset+size];offset+=size
            want=expected[seq-1][0 if kind=='inputs' else 1]
            if data!=want or count!=expected[seq-1][2]:raise RuntimeError('Payload bits differ')
            rows.append(dict(sequence=seq,pairs=count,bytes=size))
        if offset!=len(raw) or len(rows)!=3:raise RuntimeError('Truncated or lost duplicate payload')
        records[kind]=rows
    save(OUT/'checks/model_payload_capture.json',dict(passed=True,records=records,
        source_sha256=sha(WORKTREE/'src/care_collision_cdf/scripts/cdf_input_audit.py'),
        disabled_has_no_binary_files=True,duplicate_requests_kept=True,
        scope='Raw payload capture fixture only; does not recover old missing requests or qualify full RP.'))
    print('model payload capture bit patterns and duplicate requests passed')

if __name__=='__main__':run()

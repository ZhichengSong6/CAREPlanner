"""Read-only R19 derivation from retained, identity-bound native evidence."""
import argparse,struct,hashlib,math
from pathlib import Path
from collections import defaultdict
import numpy as np
from round19_protocol import stage
from round19_snapshots import backing,records,blob
from run_round8_regression import load,save

def run(root,tag,limit=0):
 o=stage(root);prefix=o/'snapshots'/tag/'float_map';data,index=backing(prefix);ix={r['sha256']:r for r in records(Path(index))};versions={}
 for row in records(Path(str(prefix)+'.versions.jsonl')):
  key=row['snapshot_key'];sha=row['sha256']
  if key in versions and versions[key]!=sha:raise ValueError('Ambiguous float source key')
  versions[key]=sha
 rows=records(Path(str(prefix)+'.tracking.jsonl'));states=[];stamps=[];sourceids=[];wire_hashes=[];previous={};unbound_prearm=[];dtype=np.dtype(dict(names=['bootstrap','test','occupancy','last'],formats=['<f4','<f4','<f4','<f8'],offsets=[16,20,28,32],itemsize=135))
 for row in rows[:limit or len(rows)]:
  if not row['snapshot_key']:
   clocks=list(o.glob('*/timing/'+tag+'/task_clock.json'))
   if len(clocks)!=1 or int(row['map_version'])!=0 or int(row['map_stamp_ns'])>=load(clocks[0])['arm_clock_ns']:raise ValueError('Unbound tracking frame inside task or nonzero version')
   unbound_prearm.append(row);continue
  sha=versions[row['snapshot_key']];r=ix[sha];raw=blob(data,r['offset'],sha);res=struct.unpack_from('<d',raw,4)[0];origin=np.array(struct.unpack_from('<ddd',raw,12));nx,ny,nz=struct.unpack_from('<iii',raw,36);decay=struct.unpack_from('<d',raw,48)[0];prior=raw[56];c=np.frombuffer(raw,dtype=dtype,count=nx*ny*nz,offset=57)
  age=int(row['map_stamp_ns'])/1e9-c['last'];free=(bool(prior)&(c['bootstrap']>.5))|(c['test']>.5)|((c['last']>=0)&(age>=0)&(age<decay*math.log(2.)-.1));state=np.where(c['occupancy']>.5,2,np.where(free,1,0)).astype('u1').reshape(nx,ny,nz)
  step=32+nz+8;wire=bytearray(nx*ny*step);meta=np.ndarray((nx,ny,4),dtype='<f8',buffer=wire,strides=(ny*step,step,8));meta[:,:,0]=origin[0]+np.arange(nx)[:,None]*res;meta[:,:,1]=origin[1]+np.arange(ny)[None,:]*res;meta[:,:,2]=origin[2];meta[:,:,3]=res
  s=np.ndarray((nx,ny,nz),dtype='u1',buffer=wire,offset=32,strides=(ny*step,step,1));s[:]=state
  v=np.ndarray((nx,ny),dtype='<u8',buffer=wire,offset=32+nz,strides=(ny*step,step));v[:]=int(row['map_version'])
  actual=hashlib.sha256(wire).hexdigest()
  if actual!=row['tracking_bytes_sha256']:raise ValueError('Native tracking wire mismatch at '+str(row))
  stamp=int(row['map_stamp_ns']);flat=state.reshape(-1)
  key=(stamp,int(row['map_version']),actual)
  if key not in previous:states.append(flat.copy());stamps.append(stamp);sourceids.append(int(row['map_version']));wire_hashes.append(actual);previous[key]=True
 if not limit:
  order=np.lexsort((sourceids,stamps));folder=o/'cache';folder.mkdir(exist_ok=True);np.savez_compressed(folder/(tag+'_grids.npz'),stamps=np.array(stamps,dtype=np.int64)[order],states=np.array(states)[order],seqs=np.zeros(len(stamps),np.int64),source_versions=np.array(sourceids,dtype=np.uint64)[order],wire_hashes=np.array(wire_hashes)[order])
  save(folder/(tag+'_grids.json'),dict(native_tracking_frames=len(rows),verified_frames=len(rows)-len(unbound_prearm),unbound_prearm_version0_frames=unbound_prearm,every_task_native_wire_sha_verified=True,every_native_wire_sha_verified=not unbound_prearm,source='Exact retained full-float source state + native publish age law and unique source version. Every included complete wire SHA equals original receipt. Unbound startup version0 frames, if any, are explicitly excluded before task arm only.',header_sequence_not_recorded=True,zero_seq_is_placeholder_unused_by_stamp_unique_diagnostics=True,actual_source_versions_retained=True,ground_partition_enabled=False,unique_stamps=len(set(stamps)),same_stamp_distinct_versions_preserved=True))
 print(tag,'exact native tracking wires verified',len(rows[:limit or len(rows)]),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('tags',nargs='+');p.add_argument('--limit',type=int,default=0);a=p.parse_args()
 for t in a.tags:run(a.root,t,a.limit)

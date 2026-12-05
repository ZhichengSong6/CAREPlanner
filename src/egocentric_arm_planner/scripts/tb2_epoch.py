"""Local recovery authorization; callers hold SharedStopLatch.guard throughout.

Safety/global stop files are never moved, overwritten, cleared or ignored.
Each recovery retains the entire old latch/epoch evidence before releasing it.
"""
import hashlib,io,json,os,struct,time
from pathlib import Path
MAGIC=0x54423245504f4348
WIRE=struct.Struct('<8Q')
def enabled():return os.environ.get('CARE_TB2_LOCAL_RECOVERY')=='true'
def base():return Path(os.environ['CARE_STOP_LATCH_FILE'])
def epoch():
    if not enabled():return [0]*8
    data=Path(str(base())+'.epoch.bin').read_bytes()
    if len(data)!=WIRE.size:raise RuntimeError('TB2 epoch absent/corrupt')
    row=list(WIRE.unpack(data))
    if row[:2]!=[MAGIC,1]:raise RuntimeError('TB2 epoch magic/schema')
    return row

def persist(path,data):
    path=Path(path);tmp=Path(str(path)+'.new')
    with tmp.open('wb') as f:f.write(data);f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)

def initialize(path):
    # Preparation only; no replacing a prior recording or a touched latch.
    p=Path(str(path)+'.epoch.bin');row=[MAGIC,1,time.monotonic_ns(),0,0,0,0,0]
    with p.open('xb') as f:f.write(WIRE.pack(*row));f.flush();os.fsync(f.fileno())
    Path(str(path)+'.authorized_commits').mkdir(exist_ok=False)

def tag(message,row,owner,kind):
    if not enabled():return
    from std_msgs.msg import MultiArrayDimension
    message.layout.dim=[MultiArrayDimension(label='care_tb2_epoch_v1:{}:{}:{}'.format(row[2],int(owner),int(kind)),size=7,stride=7)]

def command_authorized(message,row):
    if not enabled():return True
    try:
        if len(message.layout.dim)!=1 or len(message.data)!=7:return False
        prefix,generation,owner,kind=message.layout.dim[0].label.split(':')
        basic=prefix=='care_tb2_epoch_v1' and int(generation)==row[2] and 1<=int(kind)<=3 and int(owner)>=0 and (int(kind)!=1 or int(owner)>=row[3])
        if not basic:return False
        if int(kind)!=1:return True
        record=json.loads((Path(str(base())+'.authorized_commits')/('owner_'+str(int(owner))+'.json')).read_text())
        return record['epoch']==row[2] and record['execution_stamp_ns']==int(owner) and bool(record['serialized_sha256s'])
    except (OSError,ValueError,AttributeError,IndexError,KeyError,TypeError):return False

def authorize_published(message,source,approved_candidate_ns):
    """Call AFTER publish while output mutex held: ROS has set transport seq."""
    if not enabled():return
    e=epoch();owner=message.header.stamp.to_nsec()
    if owner<e[3]:raise RuntimeError('Retired trajectory cannot gain new authorization')
    stream=io.BytesIO();message.serialize(stream);digest=hashlib.sha256(stream.getvalue()).hexdigest()
    row=dict(epoch=e[2],execution_stamp_ns=owner,serialized_sha256=digest,source=source,audited_candidate_stamp_ns=int(approved_candidate_ns),published_monotonic_ns=time.monotonic_ns())
    dest=Path(str(base())+'.authorized_commits')/(digest+'.json')
    payload=(json.dumps(row,sort_keys=True)+'\n').encode()
    if dest.exists():
        old=json.loads(dest.read_text())
        if any(old[k]!=row[k] for k in ('epoch','execution_stamp_ns','serialized_sha256','source','audited_candidate_stamp_ns')):raise RuntimeError('Conflicting TB2 commit identity')
    else:
        with dest.open('xb') as f:f.write(payload);f.flush();os.fsync(f.fileno())
    owner_file=dest.parent/('owner_'+str(owner)+'.json')
    known=json.loads(owner_file.read_text()) if owner_file.exists() else dict(epoch=e[2],execution_stamp_ns=owner,serialized_sha256s=[])
    if known['epoch']!=e[2] or known['execution_stamp_ns']!=owner:raise RuntimeError('Conflicting TB2 owner generation')
    if digest not in known['serialized_sha256s']:known['serialized_sha256s'].append(digest)
    persist(owner_file,(json.dumps(known,sort_keys=True)+'\n').encode())

def recover(stop,execution_stamp_ns,audited_candidate_ns,now,ready):
    """Only a new native-safe commit, physical rest and fresh M certificate."""
    if not enabled() or not stop.latched:return False
    if Path(os.environ['CARE_GLOBAL_STOP_FILE']).exists() or stop.words[24]:return False
    if int(audited_candidate_ns)<=stop.words[6] or int(execution_stamp_ns)<=stop.words[6]:return False
    # ready is written by the measured-origin production monitor after physical
    # rest; no planner/reference position is allowed as rest evidence.
    if ready.get('safe') is not True or ready.get('physical_rest') is not True or ready.get('e_M_sha256')!=os.environ['CARE_TB2_M_SHA256']:return False
    if ready.get('latch_mono_ns')!=stop.words[5] or not 0<=now-ready['decision_ns']<=10_000_000:return False
    if not 0<=ready.get('state_age_ns',50_000_001)<=50_000_000:return False
    if ready.get('physical_rest_dwell_ns',0)<50_000_000:return False
    if not 0<=now-ready.get('physics_checked_ns',-1)<=200_000_000:return False
    old=epoch();new=[MAGIC,1,old[2]+1,int(execution_stamp_ns),int(now),stop.words[5],old[6]+1,0]
    row=dict(before_epoch=old,after_epoch=new,before_latch=list(stop.words),new_execution_stamp_ns=int(execution_stamp_ns),new_audited_candidate_ns=int(audited_candidate_ns),rest_certificate=ready,wall_ns=time.time_ns())
    ledger=Path(str(base())+'.recoveries.jsonl')
    with ledger.open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())
    persist(Path(str(base())+'.epoch.bin'),WIRE.pack(*new))
    # A zero/hold certificate from the same fresh measured-rest forecast bridges
    # the reset until the next limiter guard. Its original11ms hardware lease is retained.
    cert=dict(sequence=0,decision_ns=ready['decision_ns'],valid_until_ns=ready['decision_ns']+11_000_000,state_age_ns=ready['state_age_ns'],e_M_sha256=ready['e_M_sha256'],safe=True,prediction_m=ready['prediction_m'],proposed_velocity=[0.]*7,recovery_epoch=new[2])
    cert_path=Path(str(base())+'.tb2_certificate.json')
    persist(cert_path,(json.dumps(cert,allow_nan=False)+'\n').encode())
    persist(Path(str(cert_path)+'.bin'),struct.pack('<8Q7d',0x5442324345525431,1,0,ready['decision_ns'],ready['decision_ns']+11_000_000,new[2],1,0,*([0.]*7)))
    row['recovery_begin_mono_ns']=time.monotonic_ns()
    stop.words[2:7]=[0,int(execution_stamp_ns),0,0,0];stop.words[8:24]=[0]*16;stop.persist()
    row['recovery_end_mono_ns']=time.monotonic_ns()
    try:
        stop.record(5,6,now)
        row['completed']=True;row['after_latch']=list(stop.words)
        with ledger.open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())
    except Exception:
        stop.trip_if_below(float('nan'),.005,now,int(execution_stamp_ns))
        raise
    return True

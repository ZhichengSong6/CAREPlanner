"""Read retained ZIPs without changing any old receipt or archive."""
import hashlib,json,os,shutil,sys,zipfile
from round24_common import *
sys.path.insert(0,str(WORKTREE/'experiments/viscdf_round23'))
from cf_tb1 import NEW
for tag in NEW:
 archive=R23/'windows'/tag/'native_original.zip';rows=[]
 with zipfile.ZipFile(archive) as z:
  for name in z.namelist():
   if 'c46_obligation_' in name and name.endswith('.json'):
    data=z.read(name);value=json.loads(data);target=OUT/'VA/obligation_traces'/tag/Path(name).name
    if not target.exists():target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
    rows.append(dict(member=name,sha256=hashlib.sha256(data).hexdigest(),keys=list(value),id=value.get('c4_6_obligation_id')))
 save(OUT/'VA/obligation_traces'/tag/'index.json',rows)
 print(tag,'native compact traces',len(rows),flush=True)
# Restore one exact bag just for the original full topic inventory.
tag=NEW[0];archive=R23/'windows'/tag/'native_original.zip';temporary=TMP/'inventory.bag'
with zipfile.ZipFile(archive) as z:
 name=next(n for n in z.namelist() if n.endswith('geometry_observations.bag'));expected=json.loads((R23/'CF'/tag/'bag_inputs.json').read_text())['bag_member_sha256']
 if not temporary.exists():
  with z.open(name) as a,temporary.open('xb') as b:shutil.copyfileobj(a,b,4<<20)
 if sha(temporary)!=expected:raise RuntimeError('Retained bag member SHA mismatch')
 import rosbag
 with rosbag.Bag(str(temporary)) as bag:
  info={k:dict(type=v.msg_type,count=v.message_count) for k,v in bag.get_type_and_topic_info().topics.items()}
 save(OUT/'VA/original_bag_topics.json',dict(archive=str(archive),member=name,sha256=expected,topics=info))
 print('Topics',json.dumps(info,indent=2),flush=True)
# Verified duplicate only; the original immutable archive remains.
if sha(temporary)!=expected:raise RuntimeError('Temporary input changed')
temporary.unlink();save(OUT/'VA/temporary_duplicate_deleted.json',dict(sha256=expected,source_archive=str(archive),source_member=name,original_preserved=True))

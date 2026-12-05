"""Passive completion receipt for every native observation-target publication."""
import json,os,threading,time
from pathlib import Path
from viscdf_query_audit import QueryAudit,enabled

class PublicationAudit:
    def __init__(self,publisher):
        self.publisher=publisher;self.lock=threading.Lock();self.sequence=0
        folder=Path(os.environ['CARE_VISCDF_AUDIT_DIR']);folder.mkdir(parents=True,exist_ok=True)
        self.stream=(folder/('target_emissions_%d.jsonl'%os.getpid())).open('x',buffering=1)
        self.stream.write(json.dumps(dict(kind='enrolled',pid=os.getpid(),ros_ns=QueryAudit.stamp(),monotonic_ns=time.monotonic_ns()))+'\n')
    def __getattr__(self,name):return getattr(self.publisher,name)
    def publish(self,message):
        began=time.monotonic_ns();result=self.publisher.publish(message);end=time.monotonic_ns()
        labels=[d.label for d in message.layout.dim]
        token=next((s for s in labels if s.startswith('care_observation_') or s.startswith('care_obs_')),None)
        with self.lock:
            self.sequence+=1
            self.stream.write(json.dumps(dict(kind='emitted',pid=os.getpid(),sequence=self.sequence,
                begin_monotonic_ns=began,end_monotonic_ns=end,ros_ns=QueryAudit.stamp(),
                labels=labels,selection_event=next((s for s in labels if s.startswith('care_selection_audit_v1_')),None),observation_token=token,q=[float(v) for v in message.data]),separators=(',',':'),allow_nan=False)+'\n')
        return result

def wrap(publisher):return PublicationAudit(publisher) if enabled() else publisher

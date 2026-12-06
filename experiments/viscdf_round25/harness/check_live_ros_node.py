"""Check that the registered ROS node itself answers within the existing startup deadline."""
import argparse
import json
import os
import time
import xmlrpc.client

class DeadlineTransport(xmlrpc.client.Transport):
    def __init__(self,timeout):
        super().__init__()
        self.timeout=timeout

    def make_connection(self,host):
        connection=super().make_connection(host)
        connection.timeout=self.timeout
        return connection

def check(master,name,timeout,proxy=xmlrpc.client.ServerProxy):
    caller="/care_trial_preflight"
    start=time.monotonic();deadline=start+timeout;attempts=[]
    while time.monotonic()<deadline:
        try:
            def endpoint(uri):
                return proxy(uri,transport=DeadlineTransport(max(.001,min(.4,deadline-time.monotonic()))))
            with endpoint(master) as link:
                code,_,uri=link.lookupNode(caller,name)
            if code!=1:raise ValueError("name is unregistered")
            with endpoint(uri) as node:
                result,_,pid=node.getPid(caller)
            if result!=1 or not isinstance(pid,int) or pid<=0:raise ValueError("node did not report a PID")
            if time.monotonic()<deadline:
                return dict(ready=True,node=name,pid=pid,uri=uri,elapsed_wall_s=time.monotonic()-start,attempts=attempts)
        except (ValueError,OSError,xmlrpc.client.Error) as exc:
            attempts.append(str(exc))
        time.sleep(max(0,min(.04,deadline-time.monotonic())))
    return dict(ready=False,node=name,elapsed_wall_s=time.monotonic()-start,attempts=attempts)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--node",required=True);p.add_argument("--timeout-wall",required=True,type=float)
    a=p.parse_args();receipt=check(os.environ["ROS_MASTER_URI"],a.node,a.timeout_wall)
    print(json.dumps(receipt),flush=True);raise SystemExit(0 if receipt["ready"] else 1)

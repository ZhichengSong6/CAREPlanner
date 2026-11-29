"""Persistent GPU geometry worker for an R1 node deployed on a CPU-only PyTorch build."""
import argparse
import atexit
import importlib.util
import json
from multiprocessing.connection import Connection
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np

def freeze_geometry(runtime):
    return dict(reference_urdf_path=str(runtime.reference_urdf_path),self_filter_urdf_path=str(runtime.self_filter_urdf_path),
                q_min_np=runtime.q_min_np.tolist(),q_max_np=runtime.q_max_np.tolist(),
                **{name:float(getattr(runtime,name)) for name in ("cons_hfov","cons_vfov","cons_z_min","cons_z_max","cons_delta")})

def load_geometry(config):
    from validate_visibility_oracle import DEFAULT_SENSOR_FRAMES,URDF,find_chain_joints
    from check_visibility_self_occlusion import load_collision_primitives
    source=URDF.from_xml_file(config["reference_urdf_path"]);solid=URDF.from_xml_file(config["self_filter_urdf_path"])
    parts=load_collision_primitives(solid)
    return SimpleNamespace(**config,device="cuda",primitives=parts,
                sensor_chains=[find_chain_joints(source,"base_link",frame) for frame in DEFAULT_SENSOR_FRAMES],
                collision_chains=[find_chain_joints(solid,"base_link",p["link"]) for p in parts])

def wire_request(ident,snapshot,q,cell,deadline):
    state=np.ascontiguousarray(snapshot["state"],dtype=np.uint8)
    h=dict(id=ident,shape=state.shape,stamp_ns=snapshot["stamp_ns"],origin=list(snapshot["origin"]),
           resolution=snapshot["resolution"],frame=snapshot["frame"],q=list(q),cell=cell,deadline=deadline)
    return json.dumps(h).encode()+b"\n"+state.tobytes()

def decode(data):
    header,body=data.split(b"\n",1);h=json.loads(header)
    scene={k:h[k] for k in ("stamp_ns","origin","resolution","frame")}
    scene["state"]=np.frombuffer(body,np.uint8).reshape(h["shape"])
    return h,scene

def serve(read,write):
    for name in ("/opt/ros/noetic/lib/python3/dist-packages","/usr/lib/python3/dist-packages"):
        if name not in sys.path:sys.path.append(name)
    from viewpoint_search import ViewpointSearch
    with Connection(read,readable=True,writable=False) as requests, Connection(write,readable=False,writable=True) as replies:
        try:
            import torch
            config=json.loads(requests.recv_bytes())
            if not torch.cuda.is_available():raise RuntimeError("GPU geometry worker cannot access CUDA")
            solver=ViewpointSearch(load_geometry(config["geometry"]),config["envelope"],**config["options"])
            receipt=dict(ready=True,pid=os.getpid(),device=torch.cuda.get_device_name(0),
                         torch=torch.__version__,python=sys.executable)
            if solver.stationary_contract:
                receipt["stationary_contract"]=solver.stationary_contract
            replies.send_bytes(json.dumps(receipt).encode())
        except Exception as error:
            replies.send_bytes(json.dumps(dict(ready=False,error=repr(error))).encode())
            return
        while True:
            try:request=requests.recv_bytes()
            except EOFError:return
            h,scene=decode(request)
            result=solver.search(scene,h["q"],h["cell"],deadline_monotonic=h["deadline"])
            replies.send_bytes(json.dumps(dict(id=h["id"],result=result),default=lambda x:x.item() if isinstance(x,np.generic) else x.tolist()).encode())

class GPUViewpointProcess:
    def __init__(self,runtime,envelope,options):
        path=Path(__file__).resolve()
        manifest=os.environ.get("CARE_DEPLOYMENT_MANIFEST")
        if manifest:
            launcher=Path(json.loads(Path(manifest).read_text())["runtime"])/"scripts/launch_env.py"
            spec=importlib.util.spec_from_file_location("care_viewpoint_launch",launcher)
            env_module=importlib.util.module_from_spec(spec);spec.loader.exec_module(env_module)
            python=env_module.GPU_PYTHON
            env=env_module.interpreter_environment(os.environ,python)
        else:
            python=os.environ.get("CARE_VIEWPOINT_GPU_PYTHON",sys.executable);env=os.environ.copy()
        read,sender=os.pipe();receiver,write=os.pipe()
        self.send=Connection(sender,readable=False,writable=True)
        self.recv=Connection(receiver,readable=True,writable=False)
        try:
            self.child=subprocess.Popen([str(python),"-B",str(path),"--receive",str(read),"--reply",str(write)],
                                        pass_fds=(read,write),env=env)
        finally:
            os.close(read);os.close(write)
        self.lock=threading.Lock();self.pending=None;self.sequence=0
        try:
            self.send.send_bytes(json.dumps(dict(geometry=freeze_geometry(runtime),envelope=str(envelope),options=options)).encode())
            if not self.recv.poll(30.):raise RuntimeError("GPU geometry startup deadline expired")
            self.receipt=json.loads(self.recv.recv_bytes())
            if not self.receipt.get("ready"):raise RuntimeError(str(self.receipt))
            self.stationary_contract=self.receipt.get("stationary_contract")
        except BaseException:
            self.close();raise
        atexit.register(self.close)

    def close(self):
        self.send.close();self.recv.close()
        if self.child.poll() is None:
            self.child.terminate()
            try:self.child.wait(timeout=1.)
            except subprocess.TimeoutExpired:self.child.kill();self.child.wait()

    def search(self,snapshot,measured_q,target_cell,deadline_monotonic=None):
        start=time.monotonic();deadline=min(start+.300,deadline_monotonic or start+.300)
        def outcome(status):
            return dict(status=status,elapsed_ms=1000*(time.monotonic()-start),device="cuda",
                        target_cell=list(target_cell),snapshot_stamp_ns=snapshot["stamp_ns"])
        if not self.lock.acquire(blocking=False):return outcome("busy")
        try:
            if self.pending is not None:
                if not self.recv.poll():return outcome("busy")
                self.recv.recv_bytes();self.pending=None
            self.sequence+=1;self.pending=self.sequence
            self.send.send_bytes(wire_request(self.sequence,snapshot,measured_q,target_cell,deadline-.004))
            if not self.recv.poll(max(0,deadline-.003-time.monotonic())):return outcome("timeout")
            reply=json.loads(self.recv.recv_bytes());self.pending=None
            if reply["id"]!=self.sequence or time.monotonic()>=deadline:return outcome("timeout")
            result=reply["result"];result["gpu_worker_elapsed_ms"]=result["elapsed_ms"]
            result["elapsed_ms"]=1000*(time.monotonic()-start)
            return result
        except (BrokenPipeError,EOFError,OSError) as error:
            return dict(outcome("worker_unavailable"),detail=str(error))
        finally:self.lock.release()

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--receive",required=True,type=int);p.add_argument("--reply",required=True,type=int)
    args=p.parse_args();serve(args.receive,args.reply)

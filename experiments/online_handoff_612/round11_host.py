"""Read-only render and process evidence for one real Gazebo timing window."""
import ctypes
import ctypes.util
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time


def save(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n");tmp.replace(path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def render_env(base,mode):
    env=dict(base)
    for name in ("LIBGL_ALWAYS_SOFTWARE","GALLIUM_DRIVER","__GLX_VENDOR_LIBRARY_NAME","__NV_PRIME_RENDER_OFFLOAD"):
        env.pop(name,None)
    if mode=="software":
        env.update(LIBGL_ALWAYS_SOFTWARE="1",__GLX_VENDOR_LIBRARY_NAME="mesa",GALLIUM_DRIVER="llvmpipe")
    elif mode=="hardware":
        env.update(__GLX_VENDOR_LIBRARY_NAME="nvidia",__NV_PRIME_RENDER_OFFLOAD="1")
    else:raise ValueError("Expected hardware or software renderer")
    return env


def shell(args,env=None):
    p=subprocess.run(args,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=12)
    return {"return_code":p.returncode,"stdout":p.stdout}


def snapshot(path,env,mode):
    process=shell(["ps","-eo","user,pid,ppid,pcpu,pmem,stat,comm","--sort=-pcpu"],env)
    gpu=shell(["nvidia-smi"],env)
    glx=shell(["glxinfo","-B"],env)
    match=re.search(r"OpenGL renderer string: (.+)",glx["stdout"])
    renderer=match[1].strip() if match else None
    value=dict(wall_ns=time.time_ns(),monotonic_ns=time.monotonic_ns(),mode=mode,
        display=env.get("DISPLAY"),xauthority=env.get("XAUTHORITY"),xauthority_readable=os.access(env.get("XAUTHORITY",""),os.R_OK),
        renderer=renderer,glx=glx,cpu_processes=process,gpu_processes=gpu,
        gpu_pmon=shell(["nvidia-smi","pmon","-c","1"],env),
        competing_simulators=[line for line in process["stdout"].splitlines() if line.split() and line.split()[-1] in ("gzserver","gzserver-11.15.","rosmaster","gzclient")])
    save(path,value)
    if not renderer or not (("NVIDIA" in renderer) if mode=="hardware" else ("llvmpipe" in renderer)):
        raise RuntimeError("Requested renderer is unavailable: "+str(renderer))
    return value


def ogre_receipt(path,initial_ns,mode,sensors):
    src=Path.home()/".gazebo/ogre.log";new=src.exists() and src.stat().st_mtime_ns>initial_ns
    evidence=src.read_text(errors="replace") if new else ""
    vendor=re.findall(r"GL_VENDOR = (.+)",evidence);renderer=re.findall(r"GL_RENDERER = (.+)",evidence)
    if new:Path(path).with_suffix(".log").write_text(evidence)
    ok=bool(renderer and (("NVIDIA" in renderer[-1]) if mode=="hardware" else ("llvmpipe" in renderer[-1])))
    data=dict(actual_context_created=bool(renderer),renderer=renderer[-1] if renderer else None,
              vendor=vendor[-1] if vendor else None,current_run_ogre_log=new,
              original_mtime_ns=initial_ns,ogre_sha256=sha(src) if new else None,mode_matches=ok,
              sensor_nodes=sensors,physics_only_without_renderer=(not sensors and not renderer))
    save(path,data)
    return data


def egl_probe():
    x=ctypes.CDLL(ctypes.util.find_library("X11"));e=ctypes.CDLL(ctypes.util.find_library("EGL"))
    x.XOpenDisplay.argtypes=[ctypes.c_char_p];x.XOpenDisplay.restype=ctypes.c_void_p
    x.XCloseDisplay.argtypes=[ctypes.c_void_p]
    e.eglGetDisplay.argtypes=[ctypes.c_void_p];e.eglGetDisplay.restype=ctypes.c_void_p
    e.eglInitialize.argtypes=[ctypes.c_void_p,ctypes.POINTER(ctypes.c_int),ctypes.POINTER(ctypes.c_int)]
    e.eglQueryString.argtypes=[ctypes.c_void_p,ctypes.c_int];e.eglQueryString.restype=ctypes.c_char_p
    e.eglTerminate.argtypes=[ctypes.c_void_p]
    display=x.XOpenDisplay(None)
    if not display:return dict(initialized=False)
    handle=e.eglGetDisplay(display);major=ctypes.c_int();minor=ctypes.c_int()
    try:
        ok=e.eglInitialize(handle,ctypes.byref(major),ctypes.byref(minor))
        return dict(initialized=bool(ok),version=[major.value,minor.value],
                    vendor=e.eglQueryString(handle,0x3053).decode() if ok else None)
    finally:
        if handle:e.eglTerminate(handle)
        x.XCloseDisplay(display)

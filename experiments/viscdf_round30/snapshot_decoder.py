"""Original standalone decoder functions without legacy launcher imports.

Execute their unedited AST nodes, so the deployment PyTorch interpreter need
not import the old ROS contact-analysis/protobuf application just to read LZ4.
"""
import ast,ctypes as ct,hashlib,struct,threading
from functools import lru_cache
import numpy as np
from round25_common import *

SOURCE=ROOT/'.worktrees/online-planner-612/experiments/online_handoff_612/round19_snapshots.py'
_delta_stack=threading.local()
def load_functions(file,names):
    tree=ast.parse(Path(file).read_text());nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name in names]
    if {n.name for n in nodes}!=set(names):raise RuntimeError('Original decoder functions missing')
    code=ast.Module(body=nodes,type_ignores=[]);exec(compile(code,str(file),'exec'),globals())
load_functions(SOURCE,['backing','delta_blob','_decode_delta','blob'])
load_functions(WORKTREE/'experiments/viscdf_round23/cf_inputs.py',['native_state'])

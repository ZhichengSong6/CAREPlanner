"""Single Round31 auxiliary path authority, independent of the working directory."""
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
WORKTREE=HERE.parents[1]
marker=WORKTREE/'.git'
if marker.is_file():
    prefix,separator,value=marker.read_text().strip().partition(': ')
    assert prefix=='gitdir'and separator,'Unsupported worktree git marker'
    gitdir=Path(value)
    if not gitdir.is_absolute():gitdir=(WORKTREE/gitdir).resolve()
    common=(gitdir/(gitdir/'commondir').read_text().strip()).resolve()
    ROOT=common.parent
else:ROOT=WORKTREE
CONFIG_FILE=HERE/'paths31.json'
CONFIG=json.loads(CONFIG_FILE.read_text())
def configured(name):
    value=Path(CONFIG[name])
    return value.resolve()if value.is_absolute()else(ROOT/value).resolve()
STUDY=configured('study')
OUT=STUDY/CONFIG['round']
TMP=configured('scratch')
LEGACY_CHECKOUT=configured('legacy_checkout')
F0_SOURCE=configured('f0_source')
FROZEN_AVX=configured('frozen_avx')
CONDA_PYTHON=configured('conda_python')
PRODUCTION_GPU_PYTHON=configured('production_gpu_python')
SYSTEM_PYTHON=configured('system_python')
TRACE_METHOD_PROOF=configured('trace_method_proof')
for _number in range(22,31):globals()['R'+str(_number)]=STUDY/('viscdf_round'+str(_number))

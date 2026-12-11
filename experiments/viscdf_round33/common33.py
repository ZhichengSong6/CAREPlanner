"""Read Round32 evidence and write disjoint Round33 records."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE32 = HERE.parent / 'viscdf_round32'
sys.path.insert(0, str(CODE32))
from common32 import OUT as R32, ROOT, STUDY, WORKTREE, save, sha

OUT = STUDY / 'viscdf_round33'
TMP = ROOT / '.runtime_tmp/viscdf_round33'


def read(path):
    return json.loads(path.read_text())

"""Round34 paths. Historical records stay read-only."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE33 = HERE.parent / 'viscdf_round33'
sys.path.insert(0, str(CODE33))
from common33 import OUT as R33, R32, ROOT, STUDY, WORKTREE, read, save, sha

OUT = STUDY / 'viscdf_round34'
TMP = ROOT / '.runtime_tmp/viscdf_round34'
MONITOR = STUDY / 'viscdf_round23/disk_v2/live.json'
V6 = R33 / 'PKG/v6/manifest.json'

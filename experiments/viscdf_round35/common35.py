"""Round35 development evidence and the immutably bound Round34 inputs."""
import sys
from pathlib import Path

HERE35 = Path(__file__).resolve().parent
CODE34 = HERE35.parent / 'viscdf_round34'
sys.path.insert(0, str(CODE34))
from common34 import MONITOR, OUT as R34, R32, ROOT, STUDY, TMP as TMP34, V6, WORKTREE, read, save, sha

OUT = STUDY / 'viscdf_round35'
TMP = ROOT / '.runtime_tmp/viscdf_round35'
V7 = R34 / 'PKG/v7/manifest.json'
FAMILIES = (6, 19, 26, 39)
COHORTS = {'KM_RH': 1, 'KM_DEV': 24, 'AVR_RH': 1, 'AVR_DEV': 32}

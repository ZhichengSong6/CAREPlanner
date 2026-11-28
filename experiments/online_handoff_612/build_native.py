"""Build the P0 planner using 611's compiler, includes, target objects and link recipe."""

import argparse
from pathlib import Path
import sys

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workspace", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args()
    root = args.workspace.resolve()
    sys.path.insert(
        0,
        str(
            root
            / "experiments/unknown_task_lookahead_20261117/revisions/terminal_brake_followup"
        ),
    )
    from stage_velocity_aligned_view_probe import build, PLANNER, PACKAGE

    source = Path(__file__).resolve().parents[2]
    build(
        args.output.resolve(),
        transform=lambda _: (source / PLANNER).read_text(),
        include_directory=source / PACKAGE / "include",
    )

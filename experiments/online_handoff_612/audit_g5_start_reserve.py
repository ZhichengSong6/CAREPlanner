"""Evaluate the all-speed path reserve and the directed G4 edge on the same G5 offer maps."""
import argparse
import hashlib
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

from calibrate_tracking_envelope import MODEL, save_json, sha
from compute_fixed_mount_mask import RobotGeometry
from monitor_grid_replay import GRID, states_from_grid
from score_hard_floor import nearest_unknown, open_bag
from slow_motion_attribution import archive_case, read, STUDY

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src/egocentric_arm_planner/scripts"))
from unified_margin import LINKS, UnifiedMargin


def check(root, previous, tag, table):
    case, archive, _ = archive_case(root, tag)
    trace = read(previous / "g5" / (tag + "_viewpoint.json"))
    session, = trace["sessions"]
    if sha(archive) != trace["archive_sha256"]:
        raise ValueError("Offer and map archive identity differ")
    stamp = session["frontier_stamp_ns"]
    with ZipFile(archive) as z, open_bag(z.read("run/geometry_observations.bag")) as bag:
        versions = {states_from_grid(m).tobytes() for _, m, _ in bag.read_messages(topics=[GRID])
                    if m.header.stamp.to_nsec() == stamp}
    if len(versions) != 1:
        raise ValueError("Missing or ambiguous time-aligned map")
    state = np.frombuffer(versions.pop(), np.uint8)
    model = case / "baseline/fixed/runtime" / MODEL
    robot = RobotGeometry(model)
    g2 = UnifiedMargin.load(table, model, robot.joints)
    q = np.asarray([session["measured_q"]])
    gaps, cells = nearest_unknown(robot, LINKS, q, state[None, :], np.array([0]))
    segments = read(previous / "g4/exploration/height_clutter_6171403/selections.json")[0]["execution"]
    peaks = [s["peak_dq"] for s in segments if "peak_dq" in s]
    links = []
    for j, link in enumerate(LINKS):
        cap = g2.rows[link][1]
        all_speed = g2.at_speed(link, cap).r_m
        edge = max(g2.at(link, dq).r_m for dq in peaks)
        links.append(dict(link=link, clearance_m=float(gaps[0, j]), cell=cells[0, j].tolist(),
                          full_supported_speed_mps=cap, global_reserve_m=all_speed,
                          scripted_edge_reserve_m=edge, start_pass_global=bool(gaps[0, j] >= all_speed),
                          start_pass_edge=bool(gaps[0, j] >= edge)))
    return dict(tag=tag, archive_sha256=sha(archive), table_sha256=g2.sha256, map_ns=stamp,
                grid_sha256=hashlib.sha256(state.tobytes()).hexdigest(), measured_q=q[0].tolist(),
                measured_stamp_ns=session["measured_stamp_ns"], links=links,
                note="Edge column is an offline comparison at the start. Global column is the H3 path rule applied to the frozen G2 table.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    root = args.workspace.resolve()
    prior = root / STUDY / "612_round7"
    save_json(args.output, [check(root, prior, "c617g5finalclutter" + str(i),
                                  prior / "g1/brake_start_envelope.json") for i in (1, 2, 3)])

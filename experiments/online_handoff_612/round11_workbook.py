"""Collect measured round-eleven results in one workbook, retaining unrun registrations."""

import argparse
import csv
import json
import math
from pathlib import Path
import re

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.hyperlink import Hyperlink


TABLES = (
    ("原登记配置", "configuration_summary.csv"),
    ("修订配置", "c5r/configuration_summary.csv"),
    ("原登记逐窗", "registered_windows.csv"),
    ("修订逐窗", "c5r/registered_windows.csv"),
    ("修订种子配对", "c5r/paired_with_original.csv"),
    ("放行判定", "release_evidence.csv"),
    ("RTF负载", "a/matched_layers.csv"),
    ("时钟清单", "a/clock_decision_sites.csv"),
    ("RGB订阅", "a/rgb_subscribers.csv"),
    ("阻挡格高度", "blocking_voxel_heights.csv"),
    ("历史起始格证据", "b/starting_map_comparison/contemporary_veto_cells.csv"),
    ("历史轨迹逐帧", "b/starting_map_comparison/historical_motion_floor.csv"),
    ("保持归因", "c/hold_by_group.csv"),
    ("GCDF队列", "c/gcdf_queue_dual_clock.csv"),
    ("审核时延", "c/review_stage_dual_clock.csv"),
    ("修订保持和拒签", "c5r/c_metrics/per_window.csv"),
    ("求解到签发", "c5r/c_metrics/plan_progression.csv"),
    ("100ms补请求", "c5r/c_metrics/request_followup/requests.csv"),
)


def scalar(text):
    if text == "":
        return None
    if text in ("True", "False"):
        return text == "True"
    if re.fullmatch(r"-?(?:0|[1-9]\d*)", text):
        return int(text) if len(text.lstrip("-")) <= 15 else text
    if re.fullmatch(r"-?(?:\d+\.\d*|\d+)(?:[eE][+-]?\d+)?", text):
        if re.fullmatch(r"0\d+", text):  # Keep numbered case IDs and leading zeros.
            return text
        value = float(text)
        return value if math.isfinite(value) else text
    return text


def write_table(book, name, headers, rows):
    sheet = book.create_sheet(name)
    sheet.append(headers)
    widths = [len(h) + 3 for h in headers]
    for cell in sheet[1]:
        cell.font = Font(color="FFFFFF", bold=True)
        cell.fill = PatternFill("solid", fgColor="23495C")
        cell.alignment = Alignment(vertical="center")
    for row_number, row in enumerate(rows, start=2):
        sheet.append(row)
        for i, value in enumerate(row):
            if isinstance(value, str):
                sheet.cell(row_number, i + 1).data_type = "s"
            widths[i] = max(widths[i], min(66, len(str(value)) + 2))
    sheet.row_dimensions[1].height = 25
    sheet.freeze_panes = "B2"
    sheet.auto_filter.ref = sheet.dimensions
    for i, width in enumerate(widths, start=1):
        sheet.column_dimensions[get_column_letter(i)].width = min(66, max(13, width))
    return sheet


def build(folder, output):
    book = Workbook()
    book.remove(book.active)
    contents = []
    for name, relative in TABLES:
        with (folder / relative).open(newline="") as f:
            reader = csv.reader(f)
            sheet = write_table(book, name, next(reader), ([scalar(v) for v in row] for row in reader))
        contents.append([name, sheet.max_row - 1, relative])

    history = json.loads((folder / "b/starting_map_comparison/summary.json").read_text())
    hist = history["historical_measured_motion"]
    write_table(book, "历史轨迹配对", ["起始先验", "实测帧数", "最小有符号距离 mm", "低于5mm帧数",
                "连续段数", "首次低于5mm 仿真秒", "最近连杆", "最近格 x,y,z"], [
        [mode, hist["measured_frames"], data["d_min_mm"], data["frames_below_h"], data["episodes"],
         data["first_below_h_sim_s"], data["worst_link"], str(data["worst_cell"])]
        for mode, data in hist.items() if isinstance(data, dict) and "d_min_mm" in data
    ])
    contents.append(["历史轨迹配对", 2, "b/starting_map_comparison/historical_motion_floor.json"])

    directed = json.loads((folder / "d/q1_preregistration.json").read_text())["results"]
    certificates = {r["source_window"]: r for r in json.loads((folder / "d/native_replay.json").read_text())}
    write_table(book, "16937定向回放", ["原种子窗口", "运动秒数", "原段数", "新段数", "原生认证通过段",
                "路径最大偏差 rad", "原预测写入秒", "目标格最长有效射线 mm", "达到25mm的写格射线数"], [
        [r["source_window"], r["total_motion_s"], r["old_segments"], r["new_segments"],
         certificates[r["source_window"]]["native_g2_and_speedcap_valid_segments"],
         certificates[r["source_window"]]["issued_reference_max_edge_error_rad"], r["original_prediction_s"],
         r["native_chord_mm"][2], r["eligible_predicted_writing_rays"]] for r in directed
    ])
    contents.append(["16937定向回放", len(directed), "d/q1_preregistration.json + d/native_replay.json"])
    index = write_table(book, "目录", ["结果表", "数据行数", "研究目录内的原始资料"], contents)
    for i, (sheet, _, _) in enumerate(contents, start=2):
        cell = index.cell(i, 1)
        cell.hyperlink = Hyperlink(ref=cell.coordinate, location="'" + sheet + "'!A1")
        cell.font = Font(color="165A83", underline="single")
    book.move_sheet(index, offset=1-len(book.sheetnames))
    book.active = 0
    book.save(output)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("round", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    build(args.round, args.output)

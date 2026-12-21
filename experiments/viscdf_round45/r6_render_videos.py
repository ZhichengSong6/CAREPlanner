#!/usr/bin/env python3
"""Round 45c R6: Offline 1080p @ 30fps Dual-View H.264 Video Renderer (V1..V5).

Reads compact 30-fps bundles from STUDY/viscdf_round45/R6_videos/bundles/ and renders
1920x1080 @ 30fps, 1x simulation time, H.264 MP4s into STUDY/viscdf_round45/R6_videos/:
  - Left half (956x820): Gazebo 3D Scene View (opaque obstacles, floor grid, STL arm, target ghost)
  - Right half (956x820): 3D Map & Planning View (UNKNOWN translucent gray, OCCUPIED red,
      FREE hidden, arm-intersected UNKNOWN highlighted in bright YELLOW, 8 ToF FOV cones,
      VisCDF selected viewpoint blue ghost arm, planned trajectory polyline, target pose)
  - Top HUD (1920x76): Sim time, Mode (规划/观察/REPAIR 等待/执行/到达), Center & Geometric
      UNKNOWN distances, EE position/orientation error, demo-rerun label
  - Bottom Timeline (1920x184): Mode ribbon, explicit observation/wait/arrival event markers,
      dual Center & Geometric distance curves with live cursor.

Streams raw RGB frames directly into ffmpeg stdin (zero intermediate PNG frames on disk).
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import vtk
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

ROOT = Path("/home/zhicheng/Project/CAREPlanner")
WT = ROOT / ".worktrees/viscdf-paper-round26"
STUDY = ROOT / "outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff"
OUT45 = STUDY / "viscdf_round45"
R6_DIR = OUT45 / "R6_videos"
BUNDLES_DIR = R6_DIR / "bundles"
BJT = timezone(timedelta(hours=8))

sys.path.insert(0, str(WT / "experiments/viscdf_vis1"))
import render_vis1 as rv1  # reuse battle-tested FullArmFK, STL loader, grid centers, ToF frustum

FONT_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
FONT_MED = "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc"
plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

MODE_META = {
    0: ("#2563EB", "执行"),
    1: ("#D97706", "规划"),
    2: ("#7C3AED", "观察"),
    3: ("#DC2626", "REPAIR 等待"),
    4: ("#059669", "到达"),
}

GRID_CENTERS = rv1.GRID_CENTERS
ARM_LINKS = rv1.ARM_LINKS
SENSOR_HOUSING_LINKS = rv1.SENSOR_HOUSING_LINKS
TOF_LINKS = rv1.TOF_LINKS


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for b in iter(lambda: fh.read(4 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _load_font(path: str, size: int):
    try:
        return ImageFont.truetype(path, size)
    except Exception:
        return ImageFont.load_default()


def _make_opaque_box_actor(center, size, rgb=(0.76, 0.56, 0.36)):
    cx, cy, cz = center
    sx, sy, sz = size
    cube = vtk.vtkCubeSource()
    cube.SetCenter(cx, cy, cz)
    cube.SetXLength(sx)
    cube.SetYLength(sy)
    cube.SetZLength(sz)
    cube.Update()

    m_fill = vtk.vtkPolyDataMapper()
    m_fill.SetInputConnection(cube.GetOutputPort())
    a_fill = vtk.vtkActor()
    a_fill.SetMapper(m_fill)
    a_fill.GetProperty().SetColor(*rgb)
    a_fill.GetProperty().SetOpacity(0.94)
    a_fill.GetProperty().SetAmbient(0.28)
    a_fill.GetProperty().SetDiffuse(0.72)
    a_fill.GetProperty().SetSpecular(0.15)

    edges = vtk.vtkExtractEdges()
    edges.SetInputConnection(cube.GetOutputPort())
    m_edge = vtk.vtkPolyDataMapper()
    m_edge.SetInputConnection(edges.GetOutputPort())
    a_edge = vtk.vtkActor()
    a_edge.SetMapper(m_edge)
    a_edge.GetProperty().SetColor(0.32, 0.22, 0.14)
    a_edge.GetProperty().SetLineWidth(1.8)
    return a_fill, a_edge


def _make_polyline_actor(rgb=(0.86, 0.16, 0.86), width=3.5):
    pts = vtk.vtkPoints()
    lines = vtk.vtkCellArray()
    pd = vtk.vtkPolyData()
    pd.SetPoints(pts)
    pd.SetLines(lines)
    m = vtk.vtkPolyDataMapper()
    m.SetInputData(pd)
    a = vtk.vtkActor()
    a.SetMapper(m)
    a.GetProperty().SetColor(*rgb)
    a.GetProperty().SetLineWidth(width)
    a.GetProperty().SetOpacity(0.92)
    return a, pd


def _update_polyline(pd: vtk.vtkPolyData, xyz: np.ndarray):
    pts = vtk.vtkPoints()
    lines = vtk.vtkCellArray()
    if len(xyz) >= 2:
        arr = np.ascontiguousarray(xyz, dtype=np.float32)
        pts.SetData(numpy_to_vtk(arr, deep=1))
        pl = vtk.vtkPolyLine()
        pl.GetPointIds().SetNumberOfIds(len(xyz))
        for k in range(len(xyz)):
            pl.GetPointIds().SetId(k, k)
        lines.InsertNextCell(pl)
    pd.SetPoints(pts)
    pd.SetLines(lines)
    pd.Modified()


def _make_target_sphere(xyz, radius=0.028, rgb=(0.05, 0.78, 0.35)):
    sph = vtk.vtkSphereSource()
    sph.SetCenter(float(xyz[0]), float(xyz[1]), float(xyz[2]))
    sph.SetRadius(radius)
    sph.SetThetaResolution(20)
    sph.SetPhiResolution(20)
    m = vtk.vtkPolyDataMapper()
    m.SetInputConnection(sph.GetOutputPort())
    a = vtk.vtkActor()
    a.SetMapper(m)
    a.GetProperty().SetColor(*rgb)
    a.GetProperty().SetOpacity(0.88)
    return a


class DualViewportRenderer:
    """Renders synchronized Left (Gazebo 3D Scene) & Right (3D Map & Planning View) via offscreen VTK."""

    def __init__(self, width: int, height: int, fk: rv1.FullArmFK, meshes: dict, meta: dict):
        self.w = width
        self.h = height
        self.fk = fk
        q_goal = np.array(meta["q_goal_eval"], dtype=np.float64)
        goal_poses = fk.all_poses(q_goal)
        ee_goal = goal_poses["wrist_link3"][:3, 3]

        # Camera parameters (clear 3/4 view showing obstacles, arm, and goal)
        cam_pos = (1.42, -1.28, 1.38)
        cam_fp = (0.14, 0.04, 0.44)

        self.left_rw, self.left_ren = self._init_rw(width, height, (0.91, 0.93, 0.96), (0.80, 0.84, 0.90), cam_pos, cam_fp)
        self.right_rw, self.right_ren = self._init_rw(width, height, (0.96, 0.97, 0.99), (0.89, 0.91, 0.95), cam_pos, cam_fp)

        # ---- LEFT VIEW: Gazebo 3D Scene (opaque obstacles, floor, STL arm, target ghost) ----
        self.left_ren.AddActor(rv1._make_floor_grid(extent=1.0, step=0.10))
        for ob in meta["obstacles"]:
            af, ae = _make_opaque_box_actor(ob["center_m"], ob["size_m"])
            self.left_ren.AddActor(af)
            self.left_ren.AddActor(ae)
        self.left_arm = self._add_arm_actors(self.left_ren, meshes, opacity=1.0)
        self._add_static_ghost(self.left_ren, meshes, goal_poses, rgb=(0.08, 0.72, 0.36), opacity=0.28)
        self.left_ren.AddActor(_make_target_sphere(ee_goal, radius=0.028))

        # ---- RIGHT VIEW: 3D Map View (UNKNOWN gray, OCC red, FREE hidden, CUT YELLOW, ToF cones, VisCDF ghost, traj) ----
        self.right_ren.AddActor(rv1._make_floor_grid(extent=1.0, step=0.10))
        for ob in meta["obstacles"]:
            af, ae = rv1._make_box_wireframe_and_fill(ob["center_m"], ob["size_m"], edge_rgb=(0.55, 0.38, 0.20), fill_opacity=0.05)
            ae.GetProperty().SetLineWidth(1.2)
            ae.GetProperty().SetOpacity(0.45)
            self.right_ren.AddActor(af)
            self.right_ren.AddActor(ae)
        self.right_arm = self._add_arm_actors(self.right_ren, meshes, opacity=0.92)
        self._add_static_ghost(self.right_ren, meshes, goal_poses, rgb=(0.08, 0.72, 0.36), opacity=0.18)
        self.right_ren.AddActor(_make_target_sphere(ee_goal, radius=0.026))

        # VisCDF selected observation pose ghost arm (translucent royal blue)
        self.vp_actors = {}
        for lk in ARM_LINKS[1:]:
            if lk not in meshes:
                continue
            m = vtk.vtkPolyDataMapper()
            m.SetInputData(meshes[lk])
            a = vtk.vtkActor()
            a.SetMapper(m)
            a.GetProperty().SetColor(0.14, 0.42, 0.96)
            a.GetProperty().SetOpacity(0.36)
            a.GetProperty().SetAmbient(0.35)
            a.SetVisibility(0)
            self.right_ren.AddActor(a)
            self.vp_actors[lk] = a

        # 8 ToF FOV cones (translucent cyan wireframes)
        frust_pd = rv1._make_tof_frustum_poly(hfov_deg=55.0, vfov_deg=72.0, length=0.38)
        self.tof_actors = {}
        for lk in TOF_LINKS:
            m = vtk.vtkPolyDataMapper()
            m.SetInputData(frust_pd)
            a = vtk.vtkActor()
            a.SetMapper(m)
            a.GetProperty().SetColor(0.05, 0.68, 0.85)
            a.GetProperty().SetLineWidth(1.4)
            a.GetProperty().SetOpacity(0.55)
            self.right_ren.AddActor(a)
            self.tof_actors[lk] = a

        # Planned reference trajectory polyline
        self.traj_actor, self.traj_pd = _make_polyline_actor(rgb=(0.82, 0.12, 0.78), width=3.8)
        self.right_ren.AddActor(self.traj_actor)

        # Voxel layers: OCCUPIED red, UNKNOWN translucent gray, CUT UNKNOWN bright opaque YELLOW (FREE hidden!)
        self.occ_actor, self.occ_pd, _ = rv1._make_cube_glyph_actor(0.048, (0.86, 0.14, 0.14), opacity=0.88)
        self.unk_actor, self.unk_pd, _ = rv1._make_cube_glyph_actor(0.046, (0.58, 0.62, 0.68), opacity=0.16)
        self.cut_actor, self.cut_pd, _ = rv1._make_cube_glyph_actor(0.051, (1.00, 0.86, 0.00), opacity=0.96)
        self.right_ren.AddActor(self.occ_actor)
        self.right_ren.AddActor(self.unk_actor)
        self.right_ren.AddActor(self.cut_actor)

        self.left_w2i = vtk.vtkWindowToImageFilter()
        self.left_w2i.SetInput(self.left_rw)
        self.left_w2i.SetInputBufferTypeToRGB()
        self.left_w2i.ReadFrontBufferOff()

        self.right_w2i = vtk.vtkWindowToImageFilter()
        self.right_w2i.SetInput(self.right_rw)
        self.right_w2i.SetInputBufferTypeToRGB()
        self.right_w2i.ReadFrontBufferOff()

    @staticmethod
    def _init_rw(w, h, bg1, bg2, cam_pos, cam_fp):
        ren = vtk.vtkRenderer()
        ren.SetBackground(*bg1)
        ren.SetBackground2(*bg2)
        ren.GradientBackgroundOn()
        ren.AutomaticLightCreationOff()
        for pos, inten, col in [
            ((2.2, 2.0, 3.0), 0.95, (1.0, 0.99, 0.97)),
            ((-2.4, 1.4, 2.2), 0.55, (0.90, 0.95, 1.0)),
            ((0.3, -2.5, 1.6), 0.42, (0.95, 0.95, 1.0)),
        ]:
            lt = vtk.vtkLight()
            lt.SetPosition(*pos)
            lt.SetFocalPoint(*cam_fp)
            lt.SetIntensity(inten)
            lt.SetColor(*col)
            ren.AddLight(lt)
        cam = ren.GetActiveCamera()
        cam.SetPosition(*cam_pos)
        cam.SetFocalPoint(*cam_fp)
        cam.SetViewUp(0.0, 0.0, 1.0)
        cam.SetViewAngle(36.0)
        rw = vtk.vtkRenderWindow()
        rw.SetOffScreenRendering(1)
        rw.SetSize(w, h)
        rw.SetMultiSamples(4)
        rw.AddRenderer(ren)
        return rw, ren

    @staticmethod
    def _add_arm_actors(ren, meshes, opacity=1.0):
        link_colors = {
            "base_link": (0.28, 0.32, 0.38),
            "link1": (0.80, 0.84, 0.89),
            "link2": (0.32, 0.38, 0.46),
            "link3": (0.82, 0.86, 0.91),
            "link4": (0.34, 0.40, 0.48),
            "wrist_link1": (0.84, 0.87, 0.92),
            "wrist_link2": (0.36, 0.42, 0.50),
            "wrist_link3": (0.16, 0.55, 0.88),
        }
        actors = {}
        for lk in ARM_LINKS + SENSOR_HOUSING_LINKS:
            if lk not in meshes:
                continue
            m = vtk.vtkPolyDataMapper()
            m.SetInputData(meshes[lk])
            a = vtk.vtkActor()
            a.SetMapper(m)
            a.GetProperty().SetColor(*link_colors.get(lk, (0.15, 0.22, 0.30)))
            a.GetProperty().SetOpacity(opacity)
            a.GetProperty().SetAmbient(0.22)
            a.GetProperty().SetDiffuse(0.75)
            a.GetProperty().SetSpecular(0.32)
            a.GetProperty().SetSpecularPower(22)
            ren.AddActor(a)
            actors[lk] = a
        return actors

    @staticmethod
    def _add_static_ghost(ren, meshes, poses, rgb, opacity):
        for lk in ARM_LINKS[1:]:
            if lk not in meshes:
                continue
            m = vtk.vtkPolyDataMapper()
            m.SetInputData(meshes[lk])
            a = vtk.vtkActor()
            a.SetMapper(m)
            a.GetProperty().SetColor(*rgb)
            a.GetProperty().SetOpacity(opacity)
            a.SetUserMatrix(rv1._mat4_to_vtk(poses[lk]))
            ren.AddActor(a)

    def render_pair(
        self,
        q: np.ndarray,
        occ_xyz: np.ndarray,
        unk_xyz: np.ndarray,
        cut_xyz: np.ndarray,
        traj_xyz: np.ndarray,
        vp_q: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        poses = self.fk.all_poses(q)
        for lk, a in self.left_arm.items():
            a.SetUserMatrix(rv1._mat4_to_vtk(poses[lk]))
        for lk, a in self.right_arm.items():
            a.SetUserMatrix(rv1._mat4_to_vtk(poses[lk]))
        for lk, a in self.tof_actors.items():
            a.SetUserMatrix(rv1._mat4_to_vtk(poses[lk]))

        if vp_q is not None and len(vp_q) == 7:
            vp_poses = self.fk.all_poses(vp_q)
            for lk, a in self.vp_actors.items():
                a.SetUserMatrix(rv1._mat4_to_vtk(vp_poses[lk]))
                a.SetVisibility(1)
        else:
            for a in self.vp_actors.values():
                a.SetVisibility(0)

        rv1._update_points_poly(self.occ_pd, occ_xyz)
        rv1._update_points_poly(self.unk_pd, unk_xyz)
        rv1._update_points_poly(self.cut_pd, cut_xyz)
        _update_polyline(self.traj_pd, traj_xyz)

        self.left_rw.Render()
        self.left_w2i.Modified()
        self.left_w2i.Update()
        img_l = self.left_w2i.GetOutput()
        arr_l = vtk_to_numpy(img_l.GetPointData().GetScalars()).reshape(self.h, self.w, 3)[::-1].copy()

        self.right_rw.Render()
        self.right_w2i.Modified()
        self.right_w2i.Update()
        img_r = self.right_w2i.GetOutput()
        arr_r = vtk_to_numpy(img_r.GetPointData().GetScalars()).reshape(self.h, self.w, 3)[::-1].copy()
        return arr_l, arr_r


def build_timeline_base_image(
    t_rel_s: np.ndarray,
    modes_30: np.ndarray,
    d_center_30: np.ndarray,
    sdf_30: np.ndarray,
    events: dict,
    width: int = 1920,
    height: int = 184,
) -> Tuple[Image.Image, float, float]:
    """Pre-render crisp static bottom timeline strip (mode ribbon + event markers + dual curves)."""
    dpi = 100
    fig = plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi, facecolor="#F8FAFC")
    # Two stacked axes: top thin mode ribbon + event tags, bottom dual distance curve
    ax_m = fig.add_axes([0.045, 0.72, 0.935, 0.18])
    ax_d = fig.add_axes([0.045, 0.16, 0.935, 0.50], sharex=ax_m)

    t_end = max(1.0, float(t_rel_s[-1]))
    # Mode color ribbon
    for m_id, (col, _) in MODE_META.items():
        mask = modes_30 == m_id
        if np.any(mask):
            ax_m.fill_between(t_rel_s, 0.0, 1.0, where=mask, color=col, alpha=0.88, step="post")
    ax_m.set_xlim(0.0, t_end)
    ax_m.set_ylim(0.0, 1.0)
    ax_m.set_yticks([])
    ax_m.tick_params(axis="x", labelbottom=False, length=0)
    for sp in ax_m.spines.values():
        sp.set_visible(False)

    # Event markers: observation actions (O#), wait start/end (W#), arrival (★)
    obs_evs = events.get("observation_events", [])
    for idx_o, ev in enumerate(obs_evs[:16], 1):
        to = float(ev["t_s"])
        ax_m.axvline(to, color="#FFFFFF", lw=1.2, alpha=0.9)
        ax_m.plot(to, 0.85, marker="v", color="#4C1D95", markersize=5)
        if idx_o <= 8 or idx_o % 2 == 1:
            ax_m.text(to, 1.08, f"O{idx_o} {to:.1f}s", fontsize=7.5, color="#4C1D95", ha="center", va="bottom", fontweight="bold")

    wait_segs = events.get("wait_segments", [])
    for idx_w, seg in enumerate(wait_segs[:8], 1):
        ws, we = float(seg["start_s"]), float(seg["end_s"])
        ax_d.axvspan(ws, we, color="#FEE2E2", alpha=0.45, zorder=0)
        ax_d.axvline(ws, color="#DC2626", lw=0.8, ls=":", alpha=0.7)
        ax_d.axvline(we, color="#DC2626", lw=0.8, ls=":", alpha=0.7)
        if (we - ws) >= 0.8:
            ax_m.text(0.5 * (ws + we), 0.48, f"W{idx_w} {ws:.1f}-{we:.1f}s", fontsize=7.2, color="#FFFFFF", ha="center", va="center", fontweight="bold")

    arr_s = events.get("arrival_sim_s")
    if arr_s is not None:
        ax_m.axvline(arr_s, color="#047857", lw=2.0)
        ax_d.axvline(arr_s, color="#047857", lw=1.6, ls="-.")
        ax_m.text(arr_s, 1.08, f"★到达 {arr_s:.2f}s", fontsize=8.5, color="#047857", ha="center", va="bottom", fontweight="bold")

    # Distance curves
    ax_d.plot(t_rel_s, d_center_30, color="#1D4ED8", lw=1.8, label="中心口径 d_unk (mm)")
    ax_d.plot(t_rel_s, sdf_30, color="#D97706", lw=1.8, label="几何口径 sdf_unk (mm)")
    ax_d.axhline(5.0, color="#DC2626", lw=1.0, ls="--", alpha=0.8, label="5mm 中心底线")
    ax_d.axhline(0.0, color="#B45309", lw=1.0, ls=":", alpha=0.85, label="0mm 几何边界")
    ymin = min(-15.0, float(np.min(sdf_30)) - 5.0)
    ymax = min(140.0, max(55.0, float(np.percentile(d_center_30, 96)) + 10.0))
    ax_d.set_ylim(ymin, ymax)
    ax_d.set_ylabel("mm", fontsize=8.5, color="#334155")
    ax_d.set_xlabel("仿真时间 (s) — 模式条: 蓝=执行  橙=规划  紫=观察  红=REPAIR等待  绿=到达 | 阴影=等待段", fontsize=8.5, color="#334155")
    ax_d.grid(True, ls="--", lw=0.5, alpha=0.45)
    ax_d.tick_params(labelsize=8)
    ax_d.legend(loc="upper right", ncol=4, fontsize=7.8, framealpha=0.88)

    fig.canvas.draw()
    buf = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8).reshape(height, width, 3)
    plt.close(fig)
    x0_px = 0.045 * width
    x1_px = (0.045 + 0.935) * width
    return Image.fromarray(buf), x0_px, x1_px


def render_one_video(meta_path: Path, fk: rv1.FullArmFK, meshes: dict) -> dict:
    meta = json.loads(meta_path.read_text())
    npz = np.load(meta["npz_path"])

    t_rel_s = npz["t_rel_s"]
    t_ns_30 = npz["t_ns_30"]
    q_30 = npz["q_30"]
    d_center_30 = npz["d_center_30"]
    sdf_30 = npz["sdf_30"]
    ee_pos_err_mm = npz["ee_pos_err_mm_30"]
    ee_ori_err_rad = npz["ee_ori_err_rad_30"]
    modes_30 = npz["modes_30"]
    cut_flat = npz["cut_flat"]
    cut_offsets = npz["cut_offsets"]
    map_t_ns = npz["map_t_ns"]
    map_conf_u8 = npz["map_conf_u8"]
    map_occ_bits = npz["map_occ_bits"]
    ct_t_ns = npz["ct_t_ns"]
    ct_pts = npz["ct_pts"]
    ct_offsets = npz["ct_offsets"]
    vp_t_ns = npz["vp_t_ns"]
    vp_q = npz["vp_q"]

    n_frames = len(t_rel_s)
    fps = int(meta["fps"])
    vid = meta["vid"]
    stem = f"{vid}_sc{meta['scene_index']:02d}_r{meta['repeat']}"
    mp4_p = R6_DIR / f"{stem}.mp4"

    # Layout constants (1920 x 1080 exact)
    W, H = 1920, 1080
    TOP_H = 76
    BOT_H = 184
    MID_H = H - TOP_H - BOT_H  # 820
    HALF_W = 958               # 958 + 4 divider + 958 = 1920

    renderer = DualViewportRenderer(HALF_W, MID_H, fk, meshes, meta)
    tl_base, tl_x0, tl_x1 = build_timeline_base_image(
        t_rel_s, modes_30, d_center_30, sdf_30, meta["events"], width=W, height=BOT_H
    )

    f_title = _load_font(FONT_BOLD, 22)
    f_hud = _load_font(FONT_MED, 18)
    f_badge = _load_font(FONT_BOLD, 19)
    f_sub = _load_font(FONT_MED, 16)

    # Pre-decode OCC & UNKNOWN lookup helper per map snapshot
    map_idx_30 = np.clip(np.searchsorted(map_t_ns, t_ns_30, side="right") - 1, 0, len(map_t_ns) - 1)
    map_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    t_end = max(1e-3, float(t_rel_s[-1]))

    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264", "-preset", "medium", "-crf", "20",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(mp4_p),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    t0 = time.monotonic()

    try:
        for i in range(n_frames):
            q = q_30[i].astype(np.float64)
            mi = int(map_idx_30[i])
            if mi not in map_cache:
                occ = np.unpackbits(map_occ_bits[mi])[:33212].astype(bool)
                conf_f = map_conf_u8[mi].astype(np.float32) / 255.0
                unk = (~occ) & (conf_f <= 0.5)
                occ_xyz = GRID_CENTERS[occ & (GRID_CENTERS[:, 2] >= 0.04)]
                unk_all_xyz = GRID_CENTERS[unk]
                map_cache[mi] = (occ_xyz, unk_all_xyz)
            occ_xyz, unk_all_xyz = map_cache[mi]

            # Yellow arm-intersected UNKNOWN voxels at this exact frame
            c0, c1 = int(cut_offsets[i]), int(cut_offsets[i + 1])
            cut_cids = cut_flat[c0:c1]
            cut_xyz = GRID_CENTERS[cut_cids] if len(cut_cids) > 0 else np.zeros((0, 3), dtype=np.float32)

            # Filter translucent gray UNKNOWN voxels to within 0.38 m of arm joints & exclude yellow cut voxels
            poses = fk.all_poses(q)
            j_pts = np.array([poses[lk][:3, 3] for lk in ARM_LINKS[1:]], dtype=np.float32)
            if len(unk_all_xyz) > 0:
                d2 = np.min(np.sum((unk_all_xyz[:, None, :] - j_pts[None, :, :]) ** 2, axis=2), axis=1)
                unk_near = unk_all_xyz[d2 <= 0.38 ** 2]
            else:
                unk_near = unk_all_xyz

            # Latest committed planned trajectory
            tns = int(t_ns_30[i])
            traj_xyz = np.zeros((0, 3), dtype=np.float32)
            if len(ct_t_ns) > 0:
                ci = int(np.searchsorted(ct_t_ns, tns, side="right")) - 1
                if ci >= 0:
                    traj_xyz = ct_pts[int(ct_offsets[ci]):int(ct_offsets[ci + 1])]

            # Active VisCDF viewpoint ghost arm (shown for 4.0 s after selection or while in OBS/REPAIR mode)
            cur_vp_q = None
            if len(vp_t_ns) > 0:
                vi = int(np.searchsorted(vp_t_ns, tns, side="right")) - 1
                if vi >= 0 and (tns - int(vp_t_ns[vi])) <= 4_500_000_000:
                    cur_vp_q = vp_q[vi].astype(np.float64)

            arr_l, arr_r = renderer.render_pair(q, occ_xyz, unk_near, cut_xyz, traj_xyz, cur_vp_q)

            # Compose full 1920x1080 canvas
            canvas = Image.new("RGB", (W, H), (15, 23, 42))
            canvas.paste(Image.fromarray(arr_l), (0, TOP_H))
            canvas.paste(Image.fromarray(arr_r), (HALF_W + 4, TOP_H))
            canvas.paste(tl_base, (0, TOP_H + MID_H))

            draw = ImageDraw.Draw(canvas)
            # Top HUD bar
            draw.rectangle([0, 0, W, TOP_H], fill=(15, 23, 42))
            m_id = int(modes_30[i])
            m_hex, m_lbl = MODE_META[m_id]
            res_lbl = "成功到达" if meta["rerun_success"] else "未到达(卡住)"
            title = f"{vid} | sc{meta['scene_index']:02d}_r{meta['repeat']} ({meta['stratum']}) | {res_lbl} | 演示重跑(不计分) F3a′-F"
            draw.text((18, 10), title, fill=(248, 250, 252), font=f_title)

            # Metrics line on top HUD
            dc = float(d_center_30[i])
            dg = float(sdf_30[i])
            ep = float(ee_pos_err_mm[i])
            eo = float(ee_ori_err_rad[i])
            t_cur = float(t_rel_s[i])
            dg_col = (250, 204, 21) if dg < 0.0 else (134, 239, 172)
            dc_col = (248, 113, 113) if dc < 5.0 else (147, 197, 253)

            draw.text((18, 44), f"仿真时间: {t_cur:5.2f} s / {t_end:5.2f} s (1×)", fill=(226, 232, 240), font=f_hud)
            draw.text((380, 44), f"中心 d_unk: {dc:6.2f} mm", fill=dc_col, font=f_hud)
            draw.text((660, 44), f"几何 sdf_unk: {dg:6.2f} mm (切格 {len(cut_cids)})", fill=dg_col, font=f_hud)
            draw.text((1060, 44), f"末端误差: {ep:5.1f} mm / {eo:.2f} rad", fill=(226, 232, 240), font=f_hud)

            # Mode badge on top right
            bx0, by0, bx1, by1 = W - 260, 14, W - 20, 62
            draw.rounded_rectangle([bx0, by0, bx1, by1], radius=10, fill=m_hex)
            draw.text((bx0 + 18, by0 + 11), f"模式: {m_lbl}", fill=(255, 255, 255), font=f_badge)

            # Subtle left/right viewport subtitles + color legend on right
            draw.rectangle([10, TOP_H + 8, 340, TOP_H + 38], fill=(15, 23, 42))
            draw.text((18, TOP_H + 12), "左: Gazebo 3D 场景 (障碍物/机械臂/目标)", fill=(241, 245, 249), font=f_sub)
            draw.rectangle([HALF_W + 14, TOP_H + 8, HALF_W + 690, TOP_H + 38], fill=(15, 23, 42))
            draw.text((HALF_W + 22, TOP_H + 12), "右: 地图视角 (灰=UNKNOWN 红=OCC 黄=臂切入UNK 蓝影=VisCDF 紫线=轨迹)", fill=(241, 245, 249), font=f_sub)

            # Moving vertical playback cursor on bottom timeline
            cx = int(round(tl_x0 + (t_cur / t_end) * (tl_x1 - tl_x0)))
            draw.line([(cx, TOP_H + MID_H + 8), (cx, H - 14)], fill=(15, 23, 42), width=2)

            proc.stdin.write(canvas.tobytes())
    finally:
        if proc.stdin:
            proc.stdin.close()
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed with exit code {rc} for {mp4_p}")

    elapsed = round(time.monotonic() - t0, 1)
    sz_mb = round(mp4_p.stat().st_size / 1e6, 2)
    fsha = sha256_file(mp4_p)
    print(f"[R6_RENDER DONE] {vid} -> {mp4_p.name} ({n_frames}f, {t_end:.2f}s, {sz_mb} MB, wall={elapsed}s, sha={fsha[:12]})", flush=True)
    return {
        "vid": vid,
        "window_id": meta["r44_tag"],
        "scene": f"sc{meta['scene_index']:02d}_r{meta['repeat']}",
        "stratum": meta["stratum"],
        "criterion": meta["criterion"],
        "outcome": "到达" if meta["rerun_success"] else "卡住未到达",
        "arrival_sim_s": meta["rerun_arrival_sim_s"],
        "total_wait_s": meta["events"]["total_wait_s"],
        "center_min_mm": meta["center_min_mm"],
        "geom_min_mm": meta["geom_min_mm"],
        "geom_deepest_link": meta["geom_deepest_link"],
        "geom_lt0_duration_s": meta["geom_lt0_duration_s"],
        "key_events": {
            "n_obs": len(meta["events"]["observation_events"]),
            "obs_times_s": [e["t_s"] for e in meta["events"]["observation_events"][:10]],
            "wait_segments": meta["events"]["wait_segments"][:8],
            "arrival_sim_s": meta["events"]["arrival_sim_s"],
        },
        "source": meta["source"],
        "rerun_rtf": meta["rerun_rtf"],
        "r44_outcome": "到达" if meta["r44_success"] else "卡住未到达",
        "r44_arrival_sim_s": meta["r44_arrival_sim_s"],
        "consistent_with_r44": meta["consistent_with_r44"],
        "duration_s": meta["duration_s"],
        "size_mb": sz_mb,
        "mp4_path": str(mp4_p),
        "mp4_sha256": fsha,
    }


def main() -> None:
    fk = rv1.FullArmFK(rv1.ARM_URDF)
    meshes = {}
    for lk in ARM_LINKS + SENSOR_HOUSING_LINKS:
        stl = rv1.MESH_DIR / f"{lk}.STL"
        if stl.is_file():
            meshes[lk] = rv1._load_decimated_stl(stl, max_tris=9000)

    metas = sorted(BUNDLES_DIR.glob("V*_sc*.json"))
    assert len(metas) == 5, f"Expected 5 R6 bundles in {BUNDLES_DIR}, found {len(metas)}"

    rows = []
    for mp in metas:
        rows.append(render_one_video(mp, fk, meshes))

    idx_doc = {
        "round": "45c",
        "stage": "R6_representative_videos",
        "generated_beijing": datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S UTC+08:00"),
        "video_dir": str(R6_DIR),
        "render_method": (
            "冻结 f3ap-fast-runtime 离线重跑录像（不计分），运行期仅记录物理/地图/控制日志；"
            "离线 VTK 3D STL 双视口渲染（左=Gazebo 3D 场景实心障碍/机械臂/目标，右=实时地图 UNKNOWN 灰/OCC 红/FREE 隐藏/臂切入 UNKNOWN 亮黄 + 8 ToF 视场锥 + VisCDF 蓝幽灵臂 + 轨迹）"
            "+ Matplotlib/PIL 顶部文字叠加与底部事件时间轴，直接管道输出 ffmpeg H.264 1080p 30fps 1x MP4。"
        ),
        "videos": rows,
    }
    (R6_DIR / "R6_video_index.json").write_text(json.dumps(idx_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Markdown index table
    lines = [
        "# Round 45c R6 Representative Videos Index (F3a′-F, 1080p 30fps 1x H.264)",
        "",
        "| V | 窗口 ID | 难/易 | 结果 | 到达(s) | 等待总时长(s) | 中心/几何最近距离(mm) | 关键事件(观察/等待/到达) | 来源 | RTF | 与R44一致 | 路径 | SHA256(前12) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        ev = r["key_events"]
        obs_s = ",".join(f"{t:.1f}" for t in ev["obs_times_s"][:5]) + ("..." if ev["n_obs"] > 5 else "")
        w_s = ",".join(f"{s['start_s']:.1f}-{s['end_s']:.1f}" for s in ev["wait_segments"][:3])
        arr_str = f"{r['arrival_sim_s']:.2f}" if r["arrival_sim_s"] is not None else "未到达"
        lines.append(
            f"| {r['vid']} | `{r['window_id']}` | {r['stratum']} | {r['outcome']} | {arr_str} | {r['total_wait_s']:.2f} | "
            f"{r['center_min_mm']:.2f} / {r['geom_min_mm']:.2f} | 观察({ev['n_obs']}):{obs_s}; 等待:{w_s}; 到达:{arr_str} | "
            f"{r['source']} | {r['rerun_rtf']:.3f} | {'是' if r['consistent_with_r44'] else '否'} | `{r['mp4_path']}` | `{r['mp4_sha256'][:12]}` |"
        )
    (R6_DIR / "R6_video_index.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"=== R6 ALL 5 VIDEOS RENDERED & INDEXED in {R6_DIR} ===", flush=True)


if __name__ == "__main__":
    main()

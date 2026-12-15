#!/usr/bin/env python3
"""VIS-1 V2: Offline high-craft 3D VTK + 2D Matplotlib/PIL video renderer.

Produces for each video:
- 1920x1080 @ 30 fps MP4 (1x speed)
- 1920x1080 @ 30 fps MP4 (2x speed)
- 960x540 @ 15 fps GIF (<= 20 MB)
- 3 keyframe PNGs (1920x1080)

Streams raw RGB frames directly into ffmpeg stdin (zero intermediate frame files on disk).
"""
import argparse
import io
import json
import math
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import vtk
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

ROOT = Path('/home/zhicheng/Project/CAREPlanner')
WT = ROOT / '.worktrees/viscdf-paper-round26'
STUDY = ROOT / 'outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff'
OUT_VIS1 = STUDY / 'viscdf_vis1'

ARM_URDF = WT / 'src/arm_description/urdf/Arm.urdf'
MESH_DIR = WT / 'src/arm_description/meshes'

# Grid geometry (exact match to confidence_map_node.cpp)
X_MIN, Y_MIN, Z_MIN = -0.95, -0.95, 0.0
RES = 0.05
NX, NY, NZ = 38, 38, 23
N_CELLS = NX * NY * NZ  # 33212

# Precompute voxel centers [33212, 3]
_ix, _iy, _iz = np.meshgrid(np.arange(NX), np.arange(NY), np.arange(NZ), indexing='ij')
GRID_CENTERS = np.column_stack([
    X_MIN + _ix.ravel() * RES,
    Y_MIN + _iy.ravel() * RES,
    Z_MIN + _iz.ravel() * RES,
]).astype(np.float32)

# Voxel 21430 (ijk = (24, 19, 17)) center & bounds
CID_21430 = 21430
CTR_21430 = GRID_CENTERS[CID_21430]  # [0.25, 0.00, 0.85]

# Chinese font paths (Noto Sans CJK SC)
FONT_BOLD = '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'
FONT_MED = '/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc'
plt.rcParams['font.sans-serif'] = ['Noto Sans CJK SC', 'Noto Sans CJK JP', 'Droid Sans Fallback', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

ARM_LINKS = ['base_link', 'link1', 'link2', 'link3', 'link4', 'wrist_link1', 'wrist_link2', 'wrist_link3']
TOF_LINKS = [
    'link2_sensor1_tof_link', 'link2_sensor2_tof_link',
    'link3_sensor1_tof_link', 'link3_sensor2_tof_link',
    'link4_sensor1_tof_link', 'link4_sensor2_tof_link',
    'EE_sensor1_tof_link', 'EE_sensor2_tof_link',
]
SENSOR_HOUSING_LINKS = [
    'link2_sensor1_link', 'link2_sensor2_link',
    'link3_sensor1_link', 'link3_sensor2_link',
    'link4_sensor1_link', 'link4_sensor2_link',
    'EE_sensor1_link', 'EE_sensor2_link',
]
JOINT_NAMES = ['joint1', 'joint2', 'joint3', 'joint4', 'wrist_joint1', 'wrist_joint2', 'wrist_joint3']

STATE_COLORS = {
    0: ('#2563EB', '运动'),
    1: ('#D97706', '等待'),
    2: ('#7C3AED', '看视点'),
    3: ('#DC2626', 'REPAIR'),
    4: ('#059669', '到达'),
}


def _rpy_matrix(roll, pitch, yaw):
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=np.float64)
    return rz @ ry @ rx


def _axis_angle_matrix(axis, angle):
    a = np.asarray(axis, dtype=np.float64)
    n = np.linalg.norm(a)
    if n < 1e-12:
        return np.eye(3)
    x, y, z = a / n
    c, s = math.cos(angle), math.sin(angle)
    C = 1.0 - c
    return np.array([
        [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
        [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
        [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
    ], dtype=np.float64)


class FullArmFK:
    """Exact FK for all links, sensor housings, and 8 ToF optical frames from Arm.urdf."""

    def __init__(self, urdf_path: Path):
        root = ET.fromstring(urdf_path.read_text())
        self.parent_joint = {}
        for j in root.findall('joint'):
            name = j.attrib['name']
            jtype = j.attrib['type']
            par = j.find('parent').attrib['link']
            ch = j.find('child').attrib['link']
            org = j.find('origin')
            xyz = [float(v) for v in (org.attrib.get('xyz', '0 0 0') if org is not None else '0 0 0').split()]
            rpy = [float(v) for v in (org.attrib.get('rpy', '0 0 0') if org is not None else '0 0 0').split()]
            ax_el = j.find('axis')
            axis = [float(v) for v in (ax_el.attrib.get('xyz', '0 0 1') if ax_el is not None else '0 0 1').split()]
            T0 = np.eye(4, dtype=np.float64)
            T0[:3, :3] = _rpy_matrix(*rpy)
            T0[:3, 3] = xyz
            j_idx = JOINT_NAMES.index(name) if name in JOINT_NAMES else -1
            self.parent_joint[ch] = (par, jtype, T0, axis, j_idx)

    def all_poses(self, q):
        poses = {'base_link': np.eye(4, dtype=np.float64)}

        def get(link):
            if link in poses:
                return poses[link]
            par, jtype, T0, axis, j_idx = self.parent_joint[link]
            Tp = get(par)
            if jtype == 'revolute' and j_idx >= 0:
                Tj = np.eye(4, dtype=np.float64)
                Tj[:3, :3] = _axis_angle_matrix(axis, float(q[j_idx]))
                T = Tp @ T0 @ Tj
            else:
                T = Tp @ T0
            poses[link] = T
            return T

        for lk in ARM_LINKS + SENSOR_HOUSING_LINKS + TOF_LINKS:
            if lk in self.parent_joint or lk == 'base_link':
                get(lk)
        return poses


def _load_decimated_stl(stl_path: Path, max_tris: int = 12000):
    reader = vtk.vtkSTLReader()
    reader.SetFileName(str(stl_path))
    reader.Update()
    poly = reader.GetOutput()
    n_polys = poly.GetNumberOfPolys()
    if n_polys > max_tris:
        dec = vtk.vtkDecimatePro()
        dec.SetInputData(poly)
        dec.SetTargetReduction(max(0.0, 1.0 - max_tris / float(n_polys)))
        dec.PreserveTopologyOn()
        dec.Update()
        poly = dec.GetOutput()
    norms = vtk.vtkPolyDataNormals()
    norms.SetInputData(poly)
    norms.SetFeatureAngle(45.0)
    norms.ComputePointNormalsOn()
    norms.Update()
    return norms.GetOutput()


def _mat4_to_vtk(T):
    m = vtk.vtkMatrix4x4()
    for r in range(4):
        for c in range(4):
            m.SetElement(r, c, float(T[r, c]))
    return m


def _make_cube_glyph_actor(cube_size: float, color_rgb=None, opacity: float = 1.0, use_scalars: bool = False):
    pts = vtk.vtkPoints()
    pd = vtk.vtkPolyData()
    pd.SetPoints(pts)
    cube = vtk.vtkCubeSource()
    cube.SetXLength(cube_size)
    cube.SetYLength(cube_size)
    cube.SetZLength(cube_size)
    glyph = vtk.vtkGlyph3D()
    glyph.SetInputData(pd)
    glyph.SetSourceConnection(cube.GetOutputPort())
    glyph.ScalingOff()
    if use_scalars:
        glyph.SetColorModeToColorByScalar()
    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputConnection(glyph.GetOutputPort())
    if use_scalars:
        mapper.ScalarVisibilityOn()
        mapper.SetColorModeToDirectScalars()
    else:
        mapper.ScalarVisibilityOff()
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    prop = actor.GetProperty()
    if color_rgb is not None:
        prop.SetColor(*color_rgb)
    prop.SetOpacity(opacity)
    prop.SetAmbient(0.35)
    prop.SetDiffuse(0.65)
    prop.SetSpecular(0.15)
    return actor, pd, glyph


def _update_points_poly(pd: vtk.vtkPolyData, xyz: np.ndarray, rgb_u8: np.ndarray = None):
    pts = vtk.vtkPoints()
    if len(xyz) > 0:
        arr = np.ascontiguousarray(xyz, dtype=np.float32)
        pts.SetData(numpy_to_vtk(arr, deep=1))
    pd.SetPoints(pts)
    if rgb_u8 is not None and len(xyz) > 0:
        carr = np.ascontiguousarray(rgb_u8, dtype=np.uint8)
        vcol = numpy_to_vtk(carr, deep=1, array_type=vtk.VTK_UNSIGNED_CHAR)
        vcol.SetNumberOfComponents(3)
        vcol.SetName('Colors')
        pd.GetPointData().SetScalars(vcol)
    else:
        pd.GetPointData().SetScalars(None)
    pd.Modified()


def _make_box_wireframe_and_fill(center, size, edge_rgb=(0.92, 0.45, 0.05), fill_opacity=0.14):
    cx, cy, cz = center
    sx, sy, sz = size
    cube = vtk.vtkCubeSource()
    cube.SetCenter(cx, cy, cz)
    cube.SetXLength(sx)
    cube.SetYLength(sy)
    cube.SetZLength(sz)
    cube.Update()

    # Translucent fill
    m_fill = vtk.vtkPolyDataMapper()
    m_fill.SetInputConnection(cube.GetOutputPort())
    a_fill = vtk.vtkActor()
    a_fill.SetMapper(m_fill)
    a_fill.GetProperty().SetColor(*edge_rgb)
    a_fill.GetProperty().SetOpacity(fill_opacity)

    # Crisp edges
    edges = vtk.vtkExtractEdges()
    edges.SetInputConnection(cube.GetOutputPort())
    m_edge = vtk.vtkPolyDataMapper()
    m_edge.SetInputConnection(edges.GetOutputPort())
    a_edge = vtk.vtkActor()
    a_edge.SetMapper(m_edge)
    a_edge.GetProperty().SetColor(*edge_rgb)
    a_edge.GetProperty().SetLineWidth(2.2)
    a_edge.GetProperty().SetOpacity(0.92)
    return a_fill, a_edge


def _make_floor_grid(extent=0.95, step=0.10):
    pts = vtk.vtkPoints()
    lines = vtk.vtkCellArray()
    vals = np.arange(-extent, extent + 1e-6, step)
    pid = 0
    for v in vals:
        pts.InsertNextPoint(float(v), -extent, 0.0)
        pts.InsertNextPoint(float(v), extent, 0.0)
        ln = vtk.vtkLine()
        ln.GetPointIds().SetId(0, pid)
        ln.GetPointIds().SetId(1, pid + 1)
        lines.InsertNextCell(ln)
        pid += 2

        pts.InsertNextPoint(-extent, float(v), 0.0)
        pts.InsertNextPoint(extent, float(v), 0.0)
        ln2 = vtk.vtkLine()
        ln2.GetPointIds().SetId(0, pid)
        ln2.GetPointIds().SetId(1, pid + 1)
        lines.InsertNextCell(ln2)
        pid += 2
    pd = vtk.vtkPolyData()
    pd.SetPoints(pts)
    pd.SetLines(lines)
    m = vtk.vtkPolyDataMapper()
    m.SetInputData(pd)
    a = vtk.vtkActor()
    a.SetMapper(m)
    a.GetProperty().SetColor(0.76, 0.80, 0.85)
    a.GetProperty().SetLineWidth(1.0)
    a.GetProperty().SetOpacity(0.55)
    return a


def _make_tof_frustum_poly(hfov_deg=55.0, vfov_deg=72.0, length=0.45):
    """Frustum pyramid along +z in local sensor optical frame."""
    hx = length * math.tan(math.radians(hfov_deg * 0.5))
    hy = length * math.tan(math.radians(vfov_deg * 0.5))
    pts = vtk.vtkPoints()
    pts.InsertNextPoint(0.0, 0.0, 0.0)
    pts.InsertNextPoint(-hx, -hy, length)
    pts.InsertNextPoint(hx, -hy, length)
    pts.InsertNextPoint(hx, hy, length)
    pts.InsertNextPoint(-hx, hy, length)
    lines = vtk.vtkCellArray()
    for a, b in [(0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (2, 3), (3, 4), (4, 1)]:
        ln = vtk.vtkLine()
        ln.GetPointIds().SetId(0, a)
        ln.GetPointIds().SetId(1, b)
        lines.InsertNextCell(ln)
    pd = vtk.vtkPolyData()
    pd.SetPoints(pts)
    pd.SetLines(lines)
    return pd


class Scene3DRenderer:
    """Reusable offscreen VTK 3D viewport for one arm."""

    def __init__(self, width: int, height: int, fk: FullArmFK, meshes: dict, meta: dict, highlight_21430: bool = False):
        self.width = width
        self.height = height
        self.fk = fk
        self.highlight_21430 = highlight_21430

        self.ren = vtk.vtkRenderer()
        self.ren.SetBackground(0.95, 0.965, 0.985)
        self.ren.SetBackground2(0.86, 0.895, 0.94)
        self.ren.GradientBackgroundOn()
        self.ren.SetUseDepthPeeling(0)

        self.rw = vtk.vtkRenderWindow()
        self.rw.SetOffScreenRendering(1)
        self.rw.SetSize(width, height)
        self.rw.SetMultiSamples(4)
        self.rw.AddRenderer(self.ren)

        # Studio 3-point lighting
        self.ren.AutomaticLightCreationOff()
        for pos, inten, col in [
            ((2.2, 2.0, 3.0), 0.95, (1.0, 0.99, 0.97)),
            ((-2.4, 1.4, 2.2), 0.55, (0.90, 0.95, 1.0)),
            ((0.3, -2.5, 1.6), 0.40, (0.95, 0.95, 1.0)),
        ]:
            lt = vtk.vtkLight()
            lt.SetPosition(*pos)
            lt.SetFocalPoint(0.1, 0.0, 0.55)
            lt.SetIntensity(inten)
            lt.SetColor(*col)
            self.ren.AddLight(lt)

        # Floor grid
        self.ren.AddActor(_make_floor_grid())

        # Real scene boxes (semi-transparent orange wireframe + light fill)
        for ob in meta['obstacles']:
            af, ae = _make_box_wireframe_and_fill(ob['center_m'], ob['size_m'])
            self.ren.AddActor(af)
            self.ren.AddActor(ae)

        # Voxel 21430 highlight (Video 4)
        if highlight_21430:
            af2, ae2 = _make_box_wireframe_and_fill(CTR_21430.tolist(), [0.052, 0.052, 0.052], edge_rgb=(0.10, 0.85, 0.15), fill_opacity=0.45)
            ae2.GetProperty().SetLineWidth(4.0)
            self.ren.AddActor(af2)
            self.ren.AddActor(ae2)
            self.v21430_actors = (af2, ae2)

        # Actual robot arm actors (links + sensor housings)
        self.arm_actors = {}
        link_colors = {
            'base_link': (0.28, 0.32, 0.38),
            'link1': (0.80, 0.84, 0.89),
            'link2': (0.32, 0.38, 0.46),
            'link3': (0.82, 0.86, 0.91),
            'link4': (0.34, 0.40, 0.48),
            'wrist_link1': (0.84, 0.87, 0.92),
            'wrist_link2': (0.36, 0.42, 0.50),
            'wrist_link3': (0.16, 0.55, 0.88),
        }
        for lk in ARM_LINKS + SENSOR_HOUSING_LINKS:
            if lk not in meshes:
                continue
            m = vtk.vtkPolyDataMapper()
            m.SetInputData(meshes[lk])
            a = vtk.vtkActor()
            a.SetMapper(m)
            col = link_colors.get(lk, (0.15, 0.22, 0.30))
            a.GetProperty().SetColor(*col)
            a.GetProperty().SetAmbient(0.22)
            a.GetProperty().SetDiffuse(0.75)
            a.GetProperty().SetSpecular(0.35)
            a.GetProperty().SetSpecularPower(25)
            self.ren.AddActor(a)
            self.arm_actors[lk] = a

        # Goal ghost arm (translucent emerald green)
        self.goal_actors = {}
        q_goal = np.array(meta.get('q_goal_eval') or [0.0] * 7, dtype=np.float64)
        for lk in ARM_LINKS[1:]:
            m = vtk.vtkPolyDataMapper()
            m.SetInputData(meshes[lk])
            a = vtk.vtkActor()
            a.SetMapper(m)
            a.GetProperty().SetColor(0.08, 0.72, 0.36)
            a.GetProperty().SetOpacity(0.24)
            a.GetProperty().SetAmbient(0.35)
            self.ren.AddActor(a)
            self.goal_actors[lk] = a

        # VisCDF selected viewpoint ghost arm (translucent royal blue)
        self.vp_actors = {}
        for lk in ARM_LINKS[1:]:
            m = vtk.vtkPolyDataMapper()
            m.SetInputData(meshes[lk])
            a = vtk.vtkActor()
            a.SetMapper(m)
            a.GetProperty().SetColor(0.14, 0.42, 0.96)
            a.GetProperty().SetOpacity(0.34)
            a.GetProperty().SetAmbient(0.35)
            a.SetVisibility(0)
            self.ren.AddActor(a)
            self.vp_actors[lk] = a

        # Voxel actors:
        # - OCCUPIED above floor (z>=0.04): vivid crimson 5cm cubes; floor OCC (z<0.04): thin muted-red tiles
        # - UNKNOWN within 0.3m of arm: translucent slate-gray cubes (no clutter)
        # - FREE: crisp confidence-colored 3D points (zero fog, keeps arm & trajectories crystal clear!)
        self.occ_actor, self.occ_pd, _ = _make_cube_glyph_actor(0.048, (0.86, 0.14, 0.14), opacity=0.88, use_scalars=False)
        self.occ_floor_pd = vtk.vtkPolyData()
        _fcube = vtk.vtkCubeSource()
        _fcube.SetXLength(0.048)
        _fcube.SetYLength(0.048)
        _fcube.SetZLength(0.006)
        _fglyph = vtk.vtkGlyph3D()
        _fglyph.SetInputData(self.occ_floor_pd)
        _fglyph.SetSourceConnection(_fcube.GetOutputPort())
        _fglyph.ScalingOff()
        _fmap = vtk.vtkPolyDataMapper()
        _fmap.SetInputConnection(_fglyph.GetOutputPort())
        _fmap.ScalarVisibilityOff()
        self.occ_floor_actor = vtk.vtkActor()
        self.occ_floor_actor.SetMapper(_fmap)
        self.occ_floor_actor.GetProperty().SetColor(0.76, 0.28, 0.28)
        self.occ_floor_actor.GetProperty().SetOpacity(0.32)

        self.unk_actor, self.unk_pd, _ = _make_cube_glyph_actor(0.042, (0.46, 0.51, 0.58), opacity=0.22, use_scalars=False)

        self.free_pd = vtk.vtkPolyData()
        self.free_verts = vtk.vtkVertexGlyphFilter()
        self.free_verts.SetInputData(self.free_pd)
        _frmap = vtk.vtkPolyDataMapper()
        _frmap.SetInputConnection(self.free_verts.GetOutputPort())
        _frmap.ScalarVisibilityOn()
        _frmap.SetColorModeToDirectScalars()
        self.free_actor = vtk.vtkActor()
        self.free_actor.SetMapper(_frmap)
        self.free_actor.GetProperty().SetPointSize(3.6)
        self.free_actor.GetProperty().SetOpacity(0.36)
        self.free_actor.GetProperty().SetRenderPointsAsSpheres(1)

        self.ren.AddActor(self.occ_floor_actor)
        self.ren.AddActor(self.free_actor)
        self.ren.AddActor(self.unk_actor)
        self.ren.AddActor(self.occ_actor)

        # 8 ToF sensor FOV cones
        frustum_pd = _make_tof_frustum_poly(55.0, 72.0, 0.42)
        self.tof_actors = []
        for _ in TOF_LINKS:
            m = vtk.vtkPolyDataMapper()
            m.SetInputData(frustum_pd)
            a = vtk.vtkActor()
            a.SetMapper(m)
            a.GetProperty().SetColor(0.05, 0.68, 0.82)
            a.GetProperty().SetOpacity(0.30)
            a.GetProperty().SetLineWidth(1.3)
            self.ren.AddActor(a)
            self.tof_actors.append(a)

        # ToF return hit points (bright gold/amber dots)
        self.hit_pd = vtk.vtkPolyData()
        self.hit_verts = vtk.vtkVertexGlyphFilter()
        self.hit_verts.SetInputData(self.hit_pd)
        m_hit = vtk.vtkPolyDataMapper()
        m_hit.SetInputConnection(self.hit_verts.GetOutputPort())
        self.hit_actor = vtk.vtkActor()
        self.hit_actor.SetMapper(m_hit)
        self.hit_actor.GetProperty().SetColor(0.98, 0.72, 0.04)
        self.hit_actor.GetProperty().SetPointSize(5.5)
        self.hit_actor.GetProperty().SetRenderPointsAsSpheres(1)
        self.ren.AddActor(self.hit_actor)

        # Planned reference trajectory polyline (vivid magenta)
        self.traj_pd = vtk.vtkPolyData()
        m_tr = vtk.vtkPolyDataMapper()
        m_tr.SetInputData(self.traj_pd)
        self.traj_actor = vtk.vtkActor()
        self.traj_actor.SetMapper(m_tr)
        self.traj_actor.GetProperty().SetColor(0.85, 0.12, 0.68)
        self.traj_actor.GetProperty().SetLineWidth(4.0)
        self.ren.AddActor(self.traj_actor)

        # VisCDF target frontier points (bright blue dots)
        self.vpt_pd = vtk.vtkPolyData()
        self.vpt_verts = vtk.vtkVertexGlyphFilter()
        self.vpt_verts.SetInputData(self.vpt_pd)
        m_vpt = vtk.vtkPolyDataMapper()
        m_vpt.SetInputConnection(self.vpt_verts.GetOutputPort())
        self.vpt_actor = vtk.vtkActor()
        self.vpt_actor.SetMapper(m_vpt)
        self.vpt_actor.GetProperty().SetColor(0.05, 0.30, 0.98)
        self.vpt_actor.GetProperty().SetPointSize(11.0)
        self.vpt_actor.GetProperty().SetRenderPointsAsSpheres(1)
        self.ren.AddActor(self.vpt_actor)

        # Camera framing tuned per scene
        cam = self.ren.GetActiveCamera()
        sc = int(meta['scene'])
        if sc == 34:
            # Close-up hero framing on box_00, voxel 21430, and arm!
            cam.SetPosition(1.38, -1.28, 1.38)
            cam.SetFocalPoint(0.16, -0.02, 0.62)
        elif sc == 27:
            # Clear view through the narrow channel between box_00 and box_01
            cam.SetPosition(1.55, -1.35, 1.52)
            cam.SetFocalPoint(0.08, -0.08, 0.58)
        else:
            # Clean 3/4 isometric view for Easy sc29
            cam.SetPosition(1.58, -1.42, 1.48)
            cam.SetFocalPoint(-0.08, 0.06, 0.56)
        cam.SetViewUp(0.0, 0.0, 1.0)
        cam.SetViewAngle(36.0)
        self.ren.ResetCameraClippingRange()

        self.w2i = vtk.vtkWindowToImageFilter()
        self.w2i.SetInput(self.rw)
        self.w2i.SetInputBufferTypeToRGB()
        self.w2i.ReadFrontBufferOff()

    def set_goal(self, q_goal):
        poses = self.fk.all_poses(q_goal)
        for lk, a in self.goal_actors.items():
            a.SetUserMatrix(_mat4_to_vtk(poses[lk]))

    def project_3d_to_2d(self, xyz):
        """Project world 3D point to PIL pixel coords (x, y top-left)."""
        coord = vtk.vtkCoordinate()
        coord.SetCoordinateSystemToWorld()
        coord.SetValue(float(xyz[0]), float(xyz[1]), float(xyz[2]))
        disp = coord.GetComputedDisplayValue(self.ren)
        return int(round(disp[0])), int(round(self.height - 1 - disp[1]))

    def render_frame(self, q_act, conf_u8, occ_bool, hit_pts, traj_xyz, vp_q, vp_sensor, vp_pts):
        poses = self.fk.all_poses(q_act)
        for lk, a in self.arm_actors.items():
            a.SetUserMatrix(_mat4_to_vtk(poses[lk]))

        # Update 8 ToF FOV cones
        for idx, lk in enumerate(TOF_LINKS):
            a = self.tof_actors[idx]
            a.SetUserMatrix(_mat4_to_vtk(poses[lk]))
            if vp_q is not None and idx == vp_sensor:
                a.GetProperty().SetColor(0.12, 0.35, 0.98)
                a.GetProperty().SetOpacity(0.75)
                a.GetProperty().SetLineWidth(2.4)
            else:
                a.GetProperty().SetColor(0.05, 0.68, 0.82)
                a.GetProperty().SetOpacity(0.28)
                a.GetProperty().SetLineWidth(1.2)

        # Update VisCDF viewpoint ghost
        if vp_q is not None:
            vp_poses = self.fk.all_poses(vp_q)
            for lk, a in self.vp_actors.items():
                a.SetUserMatrix(_mat4_to_vtk(vp_poses[lk]))
                a.SetVisibility(1)
            if vp_pts is not None and len(vp_pts) > 0:
                _update_points_poly(self.vpt_pd, np.asarray(vp_pts, dtype=np.float32))
                self.vpt_actor.SetVisibility(1)
            else:
                self.vpt_actor.SetVisibility(0)
        else:
            for a in self.vp_actors.values():
                a.SetVisibility(0)
            self.vpt_actor.SetVisibility(0)

        # Arm link positions (8 origins + midpoints = 15 sample points for exact <=0.30 m UNKNOWN filter)
        arm_pts = np.array([poses[lk][:3, 3] for lk in ARM_LINKS], dtype=np.float32)
        mids = 0.5 * (arm_pts[:-1] + arm_pts[1:])
        arm_chain = np.vstack([arm_pts, mids])  # (15, 3)

        # Classify voxels from conf_u8 (0..255 -> 0..1) and occ_bool
        conf_f = conf_u8.astype(np.float32) / 255.0
        is_occ = occ_bool
        is_free = (~is_occ) & (conf_f > 0.5)
        is_unk = (~is_occ) & (conf_f <= 0.5)

        # 1. OCCUPIED voxels (vivid red cubes for obstacles z>=0.04; thin floor tiles for z<0.04)
        occ_obs = is_occ & (GRID_CENTERS[:, 2] >= 0.04)
        occ_flr = is_occ & (GRID_CENTERS[:, 2] < 0.04)
        _update_points_poly(self.occ_pd, GRID_CENTERS[occ_obs])
        _update_points_poly(self.occ_floor_pd, GRID_CENTERS[occ_flr])

        # 2. UNKNOWN voxels strictly within 0.30 m of arm chain (avoid occlusion)
        unk_xyz = GRID_CENTERS[is_unk]
        if len(unk_xyz) > 0:
            # Fast AABB prefilter around arm_chain +/- 0.31 m
            lo = arm_chain.min(axis=0) - 0.31
            hi = arm_chain.max(axis=0) + 0.31
            in_bb = np.all((unk_xyz >= lo) & (unk_xyz <= hi), axis=1)
            cand = unk_xyz[in_bb]
            if len(cand) > 0:
                d2 = np.min(np.sum((cand[:, None, :] - arm_chain[None, :, :]) ** 2, axis=2), axis=1)
                near_unk = cand[d2 <= 0.30 * 0.30]
            else:
                near_unk = np.zeros((0, 3), dtype=np.float32)
        else:
            near_unk = np.zeros((0, 3), dtype=np.float32)
        _update_points_poly(self.unk_pd, near_unk)

        # 3. FREE voxels colored by confidence (0.5 -> soft yellow-green, 1.0 -> bright cyan-teal)
        # Keep z >= 0.05 (avoid cluttering floor plane) or show all workspace free voxels
        free_mask = is_free & (GRID_CENTERS[:, 2] >= 0.04)
        free_xyz = GRID_CENTERS[free_mask]
        if len(free_xyz) > 0:
            fc = np.clip((conf_f[free_mask] - 0.5) * 2.0, 0.0, 1.0)  # 0..1
            r = np.round((0.85 * (1.0 - fc) + 0.08 * fc) * 255).astype(np.uint8)
            g = np.round((0.88 * (1.0 - fc) + 0.78 * fc) * 255).astype(np.uint8)
            b = np.round((0.35 * (1.0 - fc) + 0.72 * fc) * 255).astype(np.uint8)
            rgb = np.column_stack([r, g, b])
            _update_points_poly(self.free_pd, free_xyz, rgb)
        else:
            _update_points_poly(self.free_pd, np.zeros((0, 3), dtype=np.float32))

        # 4. ToF hit return points
        _update_points_poly(self.hit_pd, hit_pts if len(hit_pts) > 0 else np.zeros((0, 3), dtype=np.float32))

        # 5. Planned reference trajectory polyline
        if traj_xyz is not None and len(traj_xyz) >= 2:
            pts = vtk.vtkPoints()
            pts.SetData(numpy_to_vtk(np.ascontiguousarray(traj_xyz, dtype=np.float32), deep=1))
            pl = vtk.vtkPolyLine()
            pl.GetPointIds().SetNumberOfIds(len(traj_xyz))
            for k in range(len(traj_xyz)):
                pl.GetPointIds().SetId(k, k)
            cells = vtk.vtkCellArray()
            cells.InsertNextCell(pl)
            self.traj_pd.SetPoints(pts)
            self.traj_pd.SetLines(cells)
            self.traj_pd.Modified()
            self.traj_actor.SetVisibility(1)
        else:
            self.traj_actor.SetVisibility(0)

        self.rw.Render()
        self.w2i.Modified()
        self.w2i.Update()
        vimg = self.w2i.GetOutput()
        arr = vtk_to_numpy(vimg.GetPointData().GetScalars()).reshape(self.height, self.width, 3)
        return np.flipud(arr).copy()


def _fig_to_pil(fig) -> Image.Image:
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=fig.dpi)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert('RGB')


def _build_static_charts(bundle: dict, meta: dict, col_w: int, mid_h: int, bot_h: int, max_t_s: float):
    """Pre-render Mid-Right (FREE/OCC/UNK counts) and Bottom-Right (4 timelines) once per panel,
    returning (mid_img, mid_x_bounds, bot_img, bot_x_bounds) so per-frame cursor overlay is <0.5 ms!"""
    dpi = 100
    t_rel = bundle['t_rel_s']
    arm_ns = int(meta['arm_ns'])
    map_t = (bundle['map_t_ns'] - arm_ns) / 1e9
    counts = bundle['map_counts']  # [M, 3]: free, occ, unk

    # --- MID-RIGHT: FREE / OCC / UNK counts ---
    fig, ax1 = plt.subplots(figsize=(col_w / dpi, mid_h / dpi), dpi=dpi)
    fig.patch.set_facecolor('#FFFFFF')
    ax1.set_facecolor('#FAFBFC')
    ax1.plot(map_t, counts[:, 0] / 1000.0, color='#059669', lw=2.0, label='FREE (k)')
    ax1.plot(map_t, counts[:, 2] / 1000.0, color='#64748B', lw=1.8, ls='--', label='UNKNOWN (k)')
    ax1.set_xlim(0.0, max_t_s)
    ax1.set_ylim(0, 35.0)
    ax1.set_ylabel('FREE/UNK (×10³)', fontsize=8.5, color='#334155')
    ax1.tick_params(axis='both', labelsize=7.5)
    ax1.grid(True, alpha=0.25, ls=':')

    ax2 = ax1.twinx()
    ax2.plot(map_t, counts[:, 1], color='#DC2626', lw=2.0, label='OCCUPIED')
    ax2.set_ylim(0, max(50, int(counts[:, 1].max() * 1.25) + 10))
    ax2.set_ylabel('OCCUPIED', fontsize=8.5, color='#DC2626')
    ax2.tick_params(axis='y', labelsize=7.5, colors='#DC2626')

    ax1.set_title('体素状态随时间变化 (FREE / OCCUPIED / UNKNOWN)', fontsize=9.5, fontweight='bold', pad=4, color='#0F172A')
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc='upper right', fontsize=7.2, ncol=3, framealpha=0.88, borderpad=0.3, handlelength=1.4)
    fig.subplots_adjust(left=0.14, right=0.86, top=0.86, bottom=0.16)
    fig.canvas.draw()
    bbox1 = ax1.get_position()
    mid_x0 = int(round(bbox1.x0 * col_w))
    mid_x1 = int(round(bbox1.x1 * col_w))
    mid_y0 = int(round((1.0 - bbox1.y1) * mid_h))
    mid_y1 = int(round((1.0 - bbox1.y0) * mid_h))
    mid_img = _fig_to_pil(fig)

    # --- BOTTOM-RIGHT: 4 timelines ---
    fig, axes = plt.subplots(4, 1, figsize=(col_w / dpi, bot_h / dpi), dpi=dpi, sharex=True,
                             gridspec_kw={'height_ratios': [1.2, 1.2, 1.0, 0.75], 'hspace': 0.14})
    fig.patch.set_facecolor('#FFFFFF')
    d_unk = bundle['d_unk_30']
    d_box = bundle['d_box_30']
    dq_max = bundle['dq_max_30']
    states = bundle['states_30']

    # Row 1: d_unk + 5 mm line
    ax = axes[0]
    ax.set_facecolor('#FAFBFC')
    ax.plot(t_rel, d_unk, color='#0284C7', lw=1.7)
    ax.axhline(5.0, color='#DC2626', lw=1.3, ls='--', label='5 mm 安全线')
    ax.set_ylim(0, min(140.0, max(45.0, float(np.percentile(d_unk, 95)) * 1.15)))
    ax.set_ylabel('离未知\n(mm)', fontsize=8, color='#0F172A')
    ax.legend(loc='upper right', fontsize=7.0, framealpha=0.88)
    ax.grid(True, alpha=0.25, ls=':')
    ax.tick_params(labelsize=7.2)

    # Row 2: d_box (box-only)
    ax = axes[1]
    ax.set_facecolor('#FAFBFC')
    ax.plot(t_rel, d_box, color='#EA580C', lw=1.7)
    ax.axhline(5.0, color='#94A3B8', lw=1.0, ls=':')
    if meta.get('first_contact_rel_s') is not None:
        ax.axvline(meta['first_contact_rel_s'], color='#DC2626', lw=1.5, ls='-')
    ymax_b = min(600.0, max(60.0, float(np.percentile(d_box, 90)) * 1.15))
    if meta['scene'] == 34:
        ymax_b = min(220.0, ymax_b)
    ax.set_ylim(0, ymax_b)
    ax.set_ylabel('离箱子\n(mm)', fontsize=8, color='#0F172A')
    ax.grid(True, alpha=0.25, ls=':')
    ax.tick_params(labelsize=7.2)

    # Row 3: max |dq|
    ax = axes[2]
    ax.set_facecolor('#FAFBFC')
    ax.fill_between(t_rel, 0, dq_max, color='#6366F1', alpha=0.22)
    ax.plot(t_rel, dq_max, color='#4F46E5', lw=1.5)
    ax.set_ylim(0, max(1.6, float(dq_max.max()) * 1.15))
    ax.set_ylabel('关节速\n(rad/s)', fontsize=8, color='#0F172A')
    ax.grid(True, alpha=0.25, ls=':')
    ax.tick_params(labelsize=7.2)

    # Row 4: planner state strip
    ax = axes[3]
    ax.set_facecolor('#FAFBFC')
    # Draw contiguous segments
    if len(states) > 0:
        changes = np.r_[0, np.flatnonzero(np.diff(states)) + 1, len(states)]
        for a_i, b_i in zip(changes[:-1], changes[1:]):
            st_id = int(states[a_i])
            col_hex, _ = STATE_COLORS[st_id]
            t0_s = float(t_rel[a_i])
            t1_s = float(t_rel[min(b_i, len(t_rel) - 1)])
            ax.axvspan(t0_s, max(t1_s, t0_s + 0.05), color=col_hex, alpha=0.88, lw=0)
    ax.set_yticks([])
    ax.set_ylabel('状态', fontsize=8, color='#0F172A')
    ax.set_xlabel('仿真时间 t (s)', fontsize=8.5, color='#0F172A')
    ax.set_xlim(0.0, max_t_s)
    ax.tick_params(labelsize=7.2)

    # Compact legend cleanly spaced below title and above Row 1
    patches = [mpatches.Patch(color=c, label=lbl) for c, lbl in STATE_COLORS.values()]
    fig.suptitle('安全距离、速度与规划器状态时间轴', fontsize=9.5, fontweight='bold', y=0.985, color='#0F172A')
    fig.legend(handles=patches, loc='upper center', bbox_to_anchor=(0.55, 0.935), ncol=5, fontsize=7.0,
               frameon=False, handlelength=1.0, columnspacing=0.8, handletextpad=0.35)

    fig.subplots_adjust(left=0.14, right=0.96, top=0.84, bottom=0.10)
    fig.canvas.draw()
    b_top = axes[0].get_position()
    b_bot = axes[3].get_position()
    bot_x0 = int(round(b_top.x0 * col_w))
    bot_x1 = int(round(b_top.x1 * col_w))
    bot_y0 = int(round((1.0 - b_top.y1) * bot_h))
    bot_y1 = int(round((1.0 - b_bot.y0) * bot_h))
    bot_img = _fig_to_pil(fig)

    return mid_img, (mid_x0, mid_y0, mid_x1, mid_y1), bot_img, (bot_x0, bot_y0, bot_x1, bot_y1)


def _render_slice_panel(conf_u8, occ_bool, wrist_xyz, obstacles, col_w: int, top_h: int, highlight_21430: bool = False):
    """Render Top-Right: horizontal XY slice at wrist height z with confidence heatmap + 0.5 contour."""
    dpi = 100
    z_w = float(wrist_xyz[2])
    iz = int(np.clip(round((z_w - Z_MIN) / RES), 0, NZ - 1))
    z_slice = Z_MIN + iz * RES

    conf_3d = (conf_u8.astype(np.float32) / 255.0).reshape(NX, NY, NZ)
    occ_3d = occ_bool.reshape(NX, NY, NZ)
    c_sl = conf_3d[:, :, iz].T  # shape (NY, NX) for imshow(origin='lower')
    o_sl = occ_3d[:, :, iz].T

    fig, ax = plt.subplots(figsize=(col_w / dpi, top_h / dpi), dpi=dpi)
    fig.patch.set_facecolor('#FFFFFF')
    extent = [X_MIN - RES / 2, X_MIN + (NX - 0.5) * RES, Y_MIN - RES / 2, Y_MIN + (NY - 0.5) * RES]
    im = ax.imshow(c_sl, origin='lower', extent=extent, cmap='YlGnBu', vmin=0.0, vmax=1.0, interpolation='nearest', aspect='equal')

    # Overlay OCCUPIED cells in crisp crimson red
    if np.any(o_sl):
        occ_rgba = np.zeros((NY, NX, 4), dtype=np.float32)
        occ_rgba[o_sl] = [0.88, 0.12, 0.12, 0.92]
        ax.imshow(occ_rgba, origin='lower', extent=extent, interpolation='nearest', aspect='equal')

    # Draw 0.5 confidence contour line!
    xs = X_MIN + np.arange(NX) * RES
    ys = Y_MIN + np.arange(NY) * RES
    if float(c_sl.min()) < 0.5 < float(c_sl.max()):
        ax.contour(xs, ys, c_sl, levels=[0.5], colors=['#111827'], linewidths=1.5)

    # Real box cross-sections intersecting z_slice (or within +/- 0.05 m)
    for ob in obstacles:
        cx, cy, cz = ob['center_m']
        sx, sy, sz = ob['size_m']
        if abs(z_slice - cz) <= (sz * 0.5 + 0.025):
            rect = mpatches.Rectangle((cx - sx / 2, cy - sy / 2), sx, sy, fill=False,
                                      edgecolor='#EA580C', lw=1.8, ls='--')
            ax.add_patch(rect)

    # Highlight voxel 21430 if Video 4 and slice near z=0.85 m
    if highlight_21430 and abs(z_slice - 0.85) <= 0.10:
        rect2 = mpatches.Rectangle((CTR_21430[0] - 0.025, CTR_21430[1] - 0.025), 0.05, 0.05,
                                   fill=False, edgecolor='#16A34A', lw=2.2)
        ax.add_patch(rect2)
        ax.text(CTR_21430[0] + 0.04, CTR_21430[1] - 0.06, '21430', color='#15803D', fontsize=7.5, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.15', facecolor='#DCFCE7', edgecolor='#16A34A', lw=0.8))

    # Wrist position crosshair
    ax.plot(wrist_xyz[0], wrist_xyz[1], marker='+', color='#FF00AA', markersize=10, markeredgewidth=2.0)

    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label('Confidence', fontsize=7.5)
    cb.ax.tick_params(labelsize=7.0)
    ax.set_xlim(-0.85, 0.85)
    ax.set_ylim(-0.85, 0.85)
    ax.set_xlabel('X (m)', fontsize=7.8)
    ax.set_ylabel('Y (m)', fontsize=7.8)
    ax.tick_params(labelsize=7.0)
    ax.set_title(f'腕部高度水平切片 z={z_slice:.2f} m (黑线: 0.5 等值线)', fontsize=9.2, fontweight='bold', pad=4, color='#0F172A')
    fig.subplots_adjust(left=0.14, right=0.88, top=0.88, bottom=0.14)
    return _fig_to_pil(fig)


class PanelEngine:
    """Renders one complete panel (3D left + 3 stacked 2D charts right) of size (panel_w, 1080)."""

    def __init__(self, panel_w: int, panel_h: int, bundle_key: str, fk: FullArmFK, meshes: dict,
                 display_arm: str, max_t_s: float, highlight_21430: bool = False):
        self.panel_w = panel_w
        self.panel_h = panel_h
        self.display_arm = display_arm
        self.max_t_s = max_t_s
        self.highlight_21430 = highlight_21430

        bdir = OUT_VIS1 / 'V1/bundles'
        self.meta = json.loads((bdir / f'{bundle_key}.json').read_text())
        with np.load(bdir / f'{bundle_key}.npz') as npz:
            self.bundle = {k: np.array(npz[k]) for k in npz.files}

        # Split width into 3D left + 2D right column
        if panel_w >= 1800:
            self.w3d = 1180
        else:
            self.w3d = 540
        self.w2d = panel_w - self.w3d
        self.top_h = 350
        self.mid_h = 260
        self.bot_h = panel_h - self.top_h - self.mid_h  # 470

        self.scene3d = Scene3DRenderer(self.w3d, panel_h, fk, meshes, self.meta, highlight_21430=highlight_21430)
        self.scene3d.set_goal(self.bundle['q_goal'].astype(np.float64))

        self.mid_base, self.mid_box, self.bot_base, self.bot_box = _build_static_charts(
            self.bundle, self.meta, self.w2d, self.mid_h, self.bot_h, max_t_s
        )
        self._slice_cache_key = None
        self._slice_img = None

        self.font_title = ImageFont.truetype(FONT_BOLD, 22 if panel_w >= 1800 else 18)
        self.font_sub = ImageFont.truetype(FONT_MED, 16 if panel_w >= 1800 else 14)
        self.font_small = ImageFont.truetype(FONT_MED, 14 if panel_w >= 1800 else 12)
        self.font_call = ImageFont.truetype(FONT_BOLD, 18)

        self.arm_ns = int(self.meta['arm_ns'])
        self.sel_vps = self.meta.get('selected_viewpoints') or []
        self.n_frames = int(self.meta['n_frames'])

    def _active_viewpoint(self, t_rel_s: float, state_id: int):
        """Return (vp_q, vp_sensor, vp_pts) if a VisCDF viewpoint is active near t_rel_s."""
        best = None
        for vp in self.sel_vps:
            dt = t_rel_s - float(vp['t_rel_s'])
            if 0.0 <= dt <= (6.0 if state_id == 2 else 3.2):
                best = vp
        if best is None:
            return None, -1, None
        return np.array(best['q'], dtype=np.float64), int(best.get('selected_sensor', -1)), best.get('points')

    def render_at_time(self, t_s: float) -> Image.Image:
        # Clamp to available frames (hold final frame if this arm finished earlier in side-by-side!)
        fi = int(np.clip(round(t_s * 30.0), 0, self.n_frames - 1))
        t_cur = float(self.bundle['t_rel_s'][fi])
        t_ns_cur = int(self.bundle['t_ns_30'][fi])
        q_act = self.bundle['q_30'][fi].astype(np.float64)
        wrist_xyz = self.bundle['wrist_xyz_30'][fi]
        state_id = int(self.bundle['states_30'][fi])

        # Nearest preceding map snapshot
        mt = self.bundle['map_t_ns']
        mi = int(np.clip(np.searchsorted(mt, t_ns_cur, 'right') - 1, 0, len(mt) - 1))
        conf_u8 = self.bundle['map_conf_u8'][mi]
        occ_bool = np.unpackbits(self.bundle['map_occ_bits'][mi])[:N_CELLS].astype(bool)

        h0, h1 = int(self.bundle['hit_offsets'][mi]), int(self.bundle['hit_offsets'][mi + 1])
        hit_pts = self.bundle['hit_pts'][h0:h1]

        # Active committed trajectory
        ct_t = self.bundle['ct_t_ns']
        traj_xyz = None
        if len(ct_t) > 0:
            ci = int(np.searchsorted(ct_t, t_ns_cur, 'right') - 1)
            if ci >= 0 and (t_ns_cur - int(ct_t[ci])) <= 5_000_000_000:
                c0, c1 = int(self.bundle['ct_offsets'][ci]), int(self.bundle['ct_offsets'][ci + 1])
                traj_xyz = self.bundle['ct_pts'][c0:c1]

        vp_q, vp_sensor, vp_pts = self._active_viewpoint(t_cur, state_id)

        # 1. Render 3D viewport
        rgb3d = self.scene3d.render_frame(q_act, conf_u8, occ_bool, hit_pts, traj_xyz, vp_q, vp_sensor, vp_pts)
        img3d = Image.fromarray(rgb3d)
        draw3d = ImageDraw.Draw(img3d, 'RGBA')

        # Corner badge: group, scene, time, source
        src_badge = '演示重跑，不计分' if self.meta['source_kind'] == 'demo_rerun' else '第39轮计分记录'
        st_col, st_lbl = STATE_COLORS[state_id]
        line1 = f"{self.display_arm}  |  场景 {self.meta['scene']:02d} ({'难' if self.meta['stratum']=='Hard' else '易'})  |  t = {t_cur:5.2f} s"
        line2 = f"{src_badge}  |  状态: {st_lbl}"
        if self.meta['reached'] and self.meta['arrival_sim_s'] is not None and t_cur >= float(self.meta['arrival_sim_s']):
            line2 += f" ({self.meta['arrival_sim_s']:.2f}s)"
        box_w = min(self.w3d - 24, max(draw3d.textlength(line1, font=self.font_title),
                                       draw3d.textlength(line2, font=self.font_sub)) + 28)
        draw3d.rounded_rectangle([12, 12, 12 + box_w, 78], radius=10, fill=(15, 23, 42, 210))
        draw3d.text((24, 18), line1, fill=(248, 250, 252, 255), font=self.font_title)
        draw3d.text((24, 48), line2, fill=(186, 230, 253, 255) if self.meta['source_kind'] != 'demo_rerun' else (253, 224, 71, 255), font=self.font_sub)

        # Compact 3D legend strip at bottom-left
        leg = '红:OCC  灰:UNK(≤0.3m)  青绿:FREE  蓝影:VisCDF视点  绿影:目标  紫线:轨迹  橙框:真实箱  黄点:ToF'
        lw = min(self.w3d - 20, draw3d.textlength(leg, font=self.font_small) + 18)
        draw3d.rounded_rectangle([10, self.panel_h - 34, 10 + lw, self.panel_h - 8], radius=6, fill=(15, 23, 42, 185))
        draw3d.text((18, self.panel_h - 30), leg, fill=(241, 245, 249, 255), font=self.font_small)

        # Video 4 callout for voxel 21430 & contact alert
        if self.highlight_21430:
            px, py = self.scene3d.project_3d_to_2d(CTR_21430)
            # Leader line to clean upper-right callout inside 3D viewport
            tx, ty = max(24, min(self.w3d - 420, px + 95)), max(95, py - 105)
            draw3d.line([(px, py), (tx, ty + 22)], fill=(22, 163, 74, 240), width=3)
            draw3d.ellipse([px - 6, py - 6, px + 6, py + 6], fill=(34, 197, 94, 255), outline=(255, 255, 255, 255), width=2)
            ctext = '格 21430：标成 FREE 但箱子伸入 13.75 mm'
            cw = draw3d.textlength(ctext, font=self.font_call) + 22
            draw3d.rounded_rectangle([tx, ty, tx + cw, ty + 38], radius=8, fill=(20, 83, 45, 225), outline=(74, 222, 128, 255), width=2)
            draw3d.text((tx + 11, ty + 7), ctext, fill=(240, 253, 244, 255), font=self.font_call)

            fc_s = self.meta.get('first_contact_rel_s')
            if fc_s is None and self.meta.get('contacts', 0) > 0:
                fc_s = 20.776  # Verified A3 contact onset for c642r39t1f3ap34021e1 (40.326s - 19.550s)
            if fc_s is not None and t_cur >= float(fc_s):
                alert = f'接触发生 (CONTACT)  t ≥ {fc_s:.2f} s  |  wrist_link3 顶住 box_00'
                aw = draw3d.textlength(alert, font=self.font_call) + 26
                draw3d.rounded_rectangle([12, 88, 12 + aw, 126], radius=8, fill=(185, 28, 28, 230), outline=(254, 202, 202, 255), width=2)
                draw3d.text((24, 95), alert, fill=(255, 255, 255, 255), font=self.font_call)

        # 2. Top-Right slice (cached by (mi, iz))
        iz = int(np.clip(round((float(wrist_xyz[2]) - Z_MIN) / RES), 0, NZ - 1))
        ckey = (mi, iz)
        if self._slice_cache_key != ckey:
            self._slice_img = _render_slice_panel(
                conf_u8, occ_bool, wrist_xyz, self.meta['obstacles'], self.w2d, self.top_h, self.highlight_21430
            )
            self._slice_cache_key = ckey

        # 3. Mid-Right & Bottom-Right with live playhead cursor
        mid_img = self.mid_base.copy()
        dmid = ImageDraw.Draw(mid_img)
        mx0, my0, mx1, my1 = self.mid_box
        cx_m = int(round(mx0 + np.clip(t_cur / self.max_t_s, 0.0, 1.0) * (mx1 - mx0)))
        dmid.line([(cx_m, my0), (cx_m, my1)], fill=(15, 23, 42), width=2)

        bot_img = self.bot_base.copy()
        dbot = ImageDraw.Draw(bot_img)
        bx0, by0, bx1, by1 = self.bot_box
        cx_b = int(round(bx0 + np.clip(t_cur / self.max_t_s, 0.0, 1.0) * (bx1 - bx0)))
        dbot.line([(cx_b, by0), (cx_b, by1)], fill=(15, 23, 42), width=2)

        # Compose full panel
        canvas = Image.new('RGB', (self.panel_w, self.panel_h), (255, 255, 255))
        canvas.paste(img3d, (0, 0))
        canvas.paste(self._slice_img, (self.w3d, 0))
        canvas.paste(mid_img, (self.w3d, self.top_h))
        canvas.paste(bot_img, (self.w3d, self.top_h + self.mid_h))
        return canvas


def encode_video(
    name: str,
    panels_spec: list,  # 1 element for single-arm, 2 elements for side-by-side
    fk: FullArmFK,
    meshes: dict,
    keyframe_fracs=(0.18, 0.52, 0.92),
):
    t0 = time.time()
    vdir = OUT_VIS1 / 'V2' / name
    vdir.mkdir(parents=True, exist_ok=True)

    # Determine synchronized duration across panels
    bdir = OUT_VIS1 / 'V1/bundles'
    metas = [json.loads((bdir / f'{sp["key"]}.json').read_text()) for sp in panels_spec]
    dur_s = max(float(m['duration_s']) for m in metas)
    n_frames = int(round(dur_s * 30.0)) + 1

    panel_w = 1920 if len(panels_spec) == 1 else 960
    engines = [
        PanelEngine(
            panel_w=panel_w,
            panel_h=1080,
            bundle_key=sp['key'],
            fk=fk,
            meshes=meshes,
            display_arm=sp['display'],
            max_t_s=dur_s,
            highlight_21430=bool(sp.get('highlight_21430', False)),
        )
        for sp in panels_spec
    ]

    # Pick 3 keyframe indices
    if len(panels_spec) == 1 and panels_spec[0].get('highlight_21430'):
        # Video 4: pre-contact approach, contact onset (~20.8s), sustained contact
        kf_times = [6.0, 20.8, min(dur_s - 0.5, 25.5)]
        kf_indices = [int(np.clip(round(ts * 30.0), 0, n_frames - 1)) for ts in kf_times]
    else:
        kf_indices = [int(np.clip(round(f * (n_frames - 1)), 0, n_frames - 1)) for f in keyframe_fracs]
    kf_map = {idx: k + 1 for k, idx in enumerate(kf_indices)}

    mp4_1x = vdir / f'{name}_1x.mp4'
    mp4_2x = vdir / f'{name}_2x.mp4'
    gif_p = vdir / f'{name}.gif'

    cmd_1x = [
        'ffmpeg', '-y', '-loglevel', 'error',
        '-f', 'rawvideo', '-vcodec', 'rawvideo', '-pix_fmt', 'rgb24',
        '-s', '1920x1080', '-r', '30', '-i', '-',
        '-c:v', 'libx264', '-preset', 'medium', '-crf', '18',
        '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
        str(mp4_1x),
    ]
    proc = subprocess.Popen(cmd_1x, stdin=subprocess.PIPE)
    kf_paths = []

    for fi in range(n_frames):
        t_s = fi / 30.0
        if len(engines) == 1:
            frame = engines[0].render_at_time(t_s)
        else:
            left = engines[0].render_at_time(t_s)
            right = engines[1].render_at_time(t_s)
            frame = Image.new('RGB', (1920, 1080), (30, 41, 59))
            frame.paste(left, (0, 0))
            frame.paste(right, (960, 0))
            ImageDraw.Draw(frame).line([(960, 0), (960, 1080)], fill=(15, 23, 42), width=3)

        if fi in kf_map:
            kp = vdir / f'{name}_keyframe_{kf_map[fi]}.png'
            frame.save(kp)
            kf_paths.append(str(kp))

        proc.stdin.write(frame.tobytes())
        if fi % 150 == 0 or fi == n_frames - 1:
            print(f'  [{name}] frame {fi + 1}/{n_frames} (t={t_s:.1f}s) elapsed={time.time() - t0:.1f}s', flush=True)

    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f'ffmpeg 1x failed with rc={rc}')

    # Generate 2x speed MP4 (1920x1080, 30 fps)
    subprocess.run([
        'ffmpeg', '-y', '-loglevel', 'error',
        '-i', str(mp4_1x),
        '-filter:v', 'setpts=0.5*PTS', '-r', '30',
        '-c:v', 'libx264', '-preset', 'medium', '-crf', '18',
        '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
        str(mp4_2x),
    ], check=True)

    # Generate 960x540 @ 15 fps GIF <= 20 MB (auto-tune colors/speed if needed)
    pal_p = vdir / '_palette.png'
    for max_colors, speed_mult, dither in [
        (160, 1.0, 'bayer:bayer_scale=3'),
        (96, 1.0, 'bayer:bayer_scale=4'),
        (64, 1.0, 'none'),
        (96, 2.0, 'bayer:bayer_scale=3'),
        (64, 2.0, 'none'),
    ]:
        pts_f = f'setpts={1.0/speed_mult:.4f}*PTS,' if speed_mult > 1.0 else ''
        vf_pal = f'{pts_f}fps=15,scale=960:540:flags=lanczos,palettegen=max_colors={max_colors}:stats_mode=diff'
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', str(mp4_1x), '-vf', vf_pal, str(pal_p)], check=True)
        vf_gif = f'{pts_f}fps=15,scale=960:540:flags=lanczos[x];[x][1:v]paletteuse=dither={dither}:diff_mode=rectangle'
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', str(mp4_1x), '-i', str(pal_p),
                        '-lavfi', vf_gif, str(gif_p)], check=True)
        if gif_p.stat().st_size <= 20 * 1024 * 1024:
            gif_note = f'{speed_mult:.0f}x,colors={max_colors}'
            break
    if pal_p.exists():
        pal_p.unlink()

    res = dict(
        name=name,
        duration_1x_s=round(dur_s, 2),
        n_frames_1x=n_frames,
        mp4_1x=str(mp4_1x),
        mp4_1x_mb=round(mp4_1x.stat().st_size / 1e6, 2),
        mp4_2x=str(mp4_2x),
        mp4_2x_mb=round(mp4_2x.stat().st_size / 1e6, 2),
        gif=str(gif_p),
        gif_mb=round(gif_p.stat().st_size / 1e6, 2),
        gif_encoding=gif_note,
        keyframes=kf_paths,
        panels=[dict(key=sp['key'], display=sp['display'], tag=m['tag'], source_kind=m['source_kind'],
                     scene=m['scene'], reached=m['reached'], arrival_sim_s=m['arrival_sim_s'])
                for sp, m in zip(panels_spec, metas)],
        render_wall_s=round(time.time() - t0, 1),
    )
    (vdir / 'video_manifest.json').write_text(json.dumps(res, indent=2, ensure_ascii=False) + '\n')
    print(f"VIDEO_DONE {name}: dur={res['duration_1x_s']}s 1x={res['mp4_1x_mb']}MB 2x={res['mp4_2x_mb']}MB "
          f"gif={res['gif_mb']}MB ({gif_note}) wall={res['render_wall_s']}s", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', nargs='*', default=None, help='Subset of videos: v1 v2 v3 v4')
    args = ap.parse_args()

    fk = FullArmFK(ARM_URDF)
    print('Loading and decimating STL meshes...', flush=True)
    meshes = {}
    for lk in ARM_LINKS + SENSOR_HOUSING_LINKS:
        sp = MESH_DIR / f'{lk}.STL'
        if sp.is_file():
            meshes[lk] = _load_decimated_stl(sp, max_tris=10000)
    print(f'Loaded {len(meshes)} STL meshes.', flush=True)

    specs = {
        'v1': ('video1_hard_sc27_F3ap_vs_F0L', [
            dict(key='sc27_f3ap_demo', display="F3a' (主线)"),
            dict(key='sc27_f0l_demo', display='F0L (冻结基线)'),
        ]),
        'v2': ('video2_hard_sc27_F3ap_vs_AVR', [
            dict(key='sc27_f3ap_demo', display="F3a' (VisCDF选视点)"),
            dict(key='sc27_cavr_scored', display='Cand-AV-R (随机选视点)'),
        ]),
        'v3': ('video3_easy_sc29_F3ap', [
            dict(key='sc29_f3ap_demo', display="F3a' (易场景完整演示)"),
        ]),
        'v4': ('video4_sc34_contact_F3ap', [
            dict(key='sc34_f3ap_scored', display="F3a' (场景34接触分析)", highlight_21430=True),
        ]),
    }
    targets = args.only if args.only else ['v1', 'v2', 'v3', 'v4']
    results = {}
    for k in targets:
        vname, pspec = specs[k]
        results[k] = encode_video(vname, pspec, fk, meshes)

    summary_p = OUT_VIS1 / 'V2/all_videos_summary.json'
    prev = json.loads(summary_p.read_text()) if summary_p.is_file() else {}
    prev.update(results)
    summary_p.write_text(json.dumps(prev, indent=2, ensure_ascii=False) + '\n')


if __name__ == '__main__':
    main()

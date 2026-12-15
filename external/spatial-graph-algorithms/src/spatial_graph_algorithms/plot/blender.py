"""Export SpatialGraph objects to Blender scene files for Cycles rendering."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from spatial_graph_algorithms.network import SpatialGraph


class BlenderNotFoundError(RuntimeError):
    """Raised when the Blender executable cannot be located."""


class BlenderExportError(RuntimeError):
    """Raised when the Blender subprocess exits with a non-zero status."""


_DEFAULT_BLENDER_LOCATIONS = [
    "/Applications/Blender.app/Contents/MacOS/Blender",  # macOS
    "/usr/bin/blender",                                    # Linux system
    "/snap/bin/blender",                                   # Linux snap
    r"C:\Program Files\Blender Foundation\Blender\blender.exe",  # Windows
]


def _find_blender(blender_executable: str | Path | None) -> Path:
    """Locate the Blender executable, checking in priority order."""
    if blender_executable is not None:
        exe = Path(blender_executable)
        if exe.exists():
            return exe
        raise BlenderNotFoundError(
            f"Specified Blender executable not found: {exe}"
        )

    env_path = os.environ.get("BLENDER_PATH")
    if env_path:
        exe = Path(env_path)
        if exe.exists():
            return exe

    for loc in _DEFAULT_BLENDER_LOCATIONS:
        exe = Path(loc)
        if exe.exists():
            return exe

    which = shutil.which("blender")
    if which:
        return Path(which)

    raise BlenderNotFoundError(
        "Blender executable not found. Install Blender ≥ 3.6 from https://www.blender.org "
        "or set the BLENDER_PATH environment variable to the Blender executable path."
    )


def check_blender(blender_executable: str | Path | None = None) -> bool:
    """Return True if a Blender executable can be located, False otherwise.

    Parameters
    ----------
    blender_executable : str or Path, optional
        Explicit path to the Blender binary. When None, auto-detection is used.

    Returns
    -------
    bool
        True if Blender was found; False if it is not installed or not on PATH.
    """
    try:
        _find_blender(blender_executable)
        return True
    except BlenderNotFoundError:
        return False


def _auto_radii(sg: SpatialGraph) -> tuple[float, float]:
    """Compute node and edge radii that scale with graph density."""
    pos = sg.positions
    n, dim = pos.shape
    L = float((pos.max(axis=0) - pos.min(axis=0)).max())
    spacing = L / max(n, 1) ** (1.0 / dim)
    node_r = max(0.10 * spacing, 0.003)
    edge_r = max(0.25 * node_r, 0.001)
    return node_r, edge_r


def _compute_node_colors(
    values: np.ndarray,
    colormap: str,
    invert: bool = False,
) -> list[tuple[float, float, float]]:
    """Map per-node scalar values through a matplotlib colormap; return (r,g,b) list."""
    from matplotlib import colormaps

    v = np.asarray(values, dtype=float)
    v_min, v_max = float(v.min()), float(v.max())
    t = (v - v_min) / max(v_max - v_min, 1e-9)
    if invert:
        t = 1.0 - t

    cmap = colormaps[colormap]
    return [tuple(float(c) for c in cmap(float(ti))[:3]) for ti in t]


def _serialize_graph(
    sg: SpatialGraph,
) -> tuple[list[list[float]], list[tuple[int, int]], set[tuple[int, int]]]:
    """Extract positions, upper-triangle edges, and false-edge set."""
    if sg.positions is None:
        raise ValueError("sg.positions is None; cannot export to Blender")

    pos = sg.positions
    dim = pos.shape[1]
    if dim not in (2, 3):
        raise ValueError(f"positions must be 2D or 3D, got {dim}D")

    if dim == 2:
        pos = np.column_stack([pos, np.zeros(len(pos))])

    positions = pos.tolist()

    coo = sg.adjacency_matrix.tocoo()
    mask = coo.row < coo.col
    edges = list(zip(coo.row[mask].tolist(), coo.col[mask].tolist()))

    false_edges: set[tuple[int, int]] = set()
    if (
        sg.edge_metadata is not None
        and {"source", "target", "is_false"}.issubset(sg.edge_metadata.columns)
    ):
        false_rows = sg.edge_metadata[sg.edge_metadata["is_false"] == True]  # noqa: E712
        all_false = {
            (int(min(s, t)), int(max(s, t)))
            for s, t in false_rows[["source", "target"]].to_numpy()
        }
        edge_set = {(min(s, t), max(s, t)) for s, t in edges}
        false_edges = all_false & edge_set

    return positions, edges, false_edges


_SCENE_TEMPLATE = '''
import bpy
import math

# ── Clear default scene ───────────────────────────────────────────────────────
bpy.ops.wm.read_factory_settings(use_empty=True)

# ── Render engine (must precede GPU detection so scene.cycles exists) ─────────
scene = bpy.context.scene
scene.render.engine = "CYCLES"

# ── GPU auto-detection ────────────────────────────────────────────────────────
# Priority: OPTIX (fastest on NVIDIA) → CUDA → METAL → HIP → ONEAPI → CPU.
# Falls back to CPU silently on machines with no compatible GPU.
def _setup_compute_device():
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for dtype in ("OPTIX", "CUDA", "METAL", "HIP", "ONEAPI"):
        try:
            prefs.compute_device_type = dtype
            prefs.refresh_devices()
            gpus = [d for d in prefs.devices if d.type != "CPU"]
            if gpus:
                for d in prefs.devices:
                    d.use = True  # enable all (GPU tiles, CPU host)
                scene.cycles.device = "GPU"
                print(f"[blender_export] Using GPU ({dtype}): {[d.name for d in gpus]}")
                return dtype
        except Exception as exc:
            print(f"[blender_export] {dtype} unavailable: {exc}")
    prefs.compute_device_type = "NONE"
    scene.cycles.device = "CPU"
    print("[blender_export] Using CPU render")
    return "CPU"

_setup_compute_device()

# ── Materials ─────────────────────────────────────────────────────────────────
def _make_mat(name, rgb, roughness=0.2):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*rgb, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    return mat

true_mat  = _make_mat("TrueEdge",  TRUE_EDGE_COLOR)
false_mat = _make_mat("FalseEdge", FALSE_EDGE_COLOR)

# ── Node mesh (single merged mesh; numpy-built, per-loop color attribute) ──────
import bmesh as _bmesh
import numpy as _np

# Build icosphere template topology once (subdivisions=1: 42 verts, 80 tri faces)
_bm = _bmesh.new()
_bmesh.ops.create_icosphere(_bm, subdivisions=1, radius=NODE_RADIUS)
_bm.verts.ensure_lookup_table()
_bm.faces.ensure_lookup_table()
_tmpl_v = _np.array([[v.co.x, v.co.y, v.co.z] for v in _bm.verts], dtype=_np.float32)
_tmpl_f = _np.array([[v.index for v in f.verts] for f in _bm.faces], dtype=_np.int32)
_bm.free()

_n  = len(POSITIONS)
_nv = len(_tmpl_v)   # 42
_nf = len(_tmpl_f)   # 80 (all triangles)

_pos_arr   = _np.array(POSITIONS,   dtype=_np.float32)   # (n, 3)
_color_arr = _np.array(NODE_COLORS, dtype=_np.float32)   # (n, 3)

# All vertex positions: broadcast template verts over each node position
_all_verts = (_tmpl_v[_np.newaxis] + _pos_arr[:, _np.newaxis]).reshape(-1, 3)

# All face indices: shift template face indices by per-node vertex offset
_offsets   = _np.arange(_n, dtype=_np.int32)[:, None, None] * _nv
_all_faces = (_tmpl_f[_np.newaxis] + _offsets).reshape(-1, 3)

# Loop colors: expand node color → face → 3 loops (same color per face's corners)
_node_rgba   = _np.concatenate([_color_arr, _np.ones((_n, 1), dtype=_np.float32)], axis=1)
_loop_colors = _np.repeat(_np.repeat(_node_rgba, _nf, axis=0), 3, axis=0)  # (n*nf*3, 4)

node_mesh = bpy.data.meshes.new("Nodes")
node_mesh.vertices.add(_n * _nv)
node_mesh.vertices.foreach_set("co", _all_verts.ravel())
node_mesh.loops.add(_n * _nf * 3)
node_mesh.loops.foreach_set("vertex_index", _all_faces.ravel())
node_mesh.polygons.add(_n * _nf)
node_mesh.polygons.foreach_set("loop_start", _np.arange(_n * _nf, dtype=_np.int32) * 3)
node_mesh.polygons.foreach_set("loop_total",  _np.full(_n * _nf, 3, dtype=_np.int32))
node_mesh.update(calc_edges=True)
node_mesh.validate()

_col_attr = node_mesh.color_attributes.new(name="NodeColor", type="FLOAT_COLOR", domain="CORNER")
_col_attr.data.foreach_set("color", _loop_colors.ravel())

_node_mat = bpy.data.materials.new("NodesMat")
_node_mat.use_nodes = True
_nt = _node_mat.node_tree
_nt.nodes.clear()
_out  = _nt.nodes.new("ShaderNodeOutputMaterial")
_bsdf = _nt.nodes.new("ShaderNodeBsdfPrincipled")
_attr = _nt.nodes.new("ShaderNodeAttribute")
_attr.attribute_name = "NodeColor"
_attr.attribute_type = "GEOMETRY"
_nt.links.new(_attr.outputs["Color"], _bsdf.inputs["Base Color"])
_bsdf.inputs["Roughness"].default_value = 0.15
_nt.links.new(_bsdf.outputs["BSDF"], _out.inputs["Surface"])
node_mesh.materials.append(_node_mat)

collection = bpy.context.collection
node_obj = bpy.data.objects.new("Nodes", node_mesh)
collection.objects.link(node_obj)

# ── Edges (two multi-spline POLY curve objects: true edges and false edges) ───
def _edge_curve(name, mat):
    c = bpy.data.curves.new(name, type="CURVE")
    c.dimensions = "3D"
    c.bevel_depth = EDGE_RADIUS
    c.bevel_resolution = 2
    c.materials.append(mat)
    return c

_true_c  = _edge_curve("TrueEdges",  true_mat)
_false_c = _edge_curve("FalseEdges", false_mat)

for src, tgt in EDGES:
    p0, p1 = POSITIONS[src], POSITIONS[tgt]
    key = (min(src, tgt), max(src, tgt))
    c = _false_c if key in FALSE_EDGES else _true_c
    sp = c.splines.new("POLY")
    sp.points.add(1)
    sp.points[0].co = (p0[0], p0[1], p0[2], 1.0)
    sp.points[1].co = (p1[0], p1[1], p1[2], 1.0)

for _ename, _ec in [("TrueEdges", _true_c), ("FalseEdges", _false_c)]:
    if _ec.splines:
        _eobj = bpy.data.objects.new(_ename, _ec)
        collection.objects.link(_eobj)

# ── Scene bounds ──────────────────────────────────────────────────────────────
xs = [p[0] for p in POSITIONS]
ys = [p[1] for p in POSITIONS]
zs = [p[2] for p in POSITIONS]
cx, cy, cz = sum(xs) / len(xs), sum(ys) / len(ys), sum(zs) / len(zs)
extent = max(max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs), 1e-6)
r = max(extent / 2.0, 0.5)

# ── Lighting ──────────────────────────────────────────────────────────────────
def _area_light(name, location, energy, size):
    ld = bpy.data.lights.new(name, type="AREA")
    ld.energy = energy
    ld.size = size
    obj = bpy.data.objects.new(name, ld)
    collection.objects.link(obj)
    obj.location = location
    return obj

key_energy = 600.0 * r * r
key_size = r * KEY_LIGHT_SIZE_FACTOR
_area_light("KeyLight",  (cx - r*2, cy - r*2, cz + r*3), key_energy, key_size)
_area_light("FillLight", (cx + r*2, cy - r, cz + r*2),
            key_energy * FILL_LIGHT_RATIO, key_size * 1.5)

sun_data = bpy.data.lights.new("Sun", type="SUN")
sun_data.energy = 0.5
sun_obj = bpy.data.objects.new("Sun", sun_data)
collection.objects.link(sun_obj)
sun_obj.location = (cx, cy, cz + r * 5)

# ── World (dark background) ───────────────────────────────────────────────────
world = bpy.data.worlds.new("World")
scene.world = world
world.use_nodes = True
world.node_tree.nodes["Background"].inputs["Color"].default_value = (*BACKGROUND_COLOR, 1.0)
world.node_tree.nodes["Background"].inputs["Strength"].default_value = WORLD_BACKGROUND_STRENGTH

# ── Camera ────────────────────────────────────────────────────────────────────
# Orbit empty at graph centroid; camera parents to it for animation.
empty = bpy.data.objects.new("OrbitTarget", None)
empty.location = (cx, cy, cz)
collection.objects.link(empty)

cam_data = bpy.data.cameras.new("Camera")
# 35 mm lens on 36 mm sensor → ~54° HFOV; ensures full graph fits at 4.5r distance.
cam_data.lens = 35.0
d_cam = r * 4.5
cam_obj = bpy.data.objects.new("Camera", cam_data)
cam_obj.location = (cx, cy - d_cam, cz + r * 0.8)
collection.objects.link(cam_obj)
scene.camera = cam_obj
cam_obj.parent = empty

tc = cam_obj.constraints.new(type="TRACK_TO")
tc.target = empty
tc.track_axis = "TRACK_NEGATIVE_Z"
tc.up_axis = "UP_Y"

# Orbit animation: 360° over 120 frames at 24 fps.
scene.frame_start = 1
scene.frame_end = 120
# Set LINEAR before keyframes so all inherit it (Action.fcurves changed in Blender 4+).
bpy.context.preferences.edit.keyframe_new_interpolation_type = "LINEAR"
empty.rotation_euler = (0.0, 0.0, 0.0)
empty.keyframe_insert("rotation_euler", frame=1)
empty.rotation_euler = (0.0, 0.0, math.radians(360))
empty.keyframe_insert("rotation_euler", frame=120)

# ── Render settings ───────────────────────────────────────────────────────────
scene.cycles.samples = SAMPLES
scene.cycles.use_denoising = True
scene.render.resolution_x = RESOLUTION[0]
scene.render.resolution_y = RESOLUTION[1]
scene.render.image_settings.file_format = "PNG"

# ── Save ──────────────────────────────────────────────────────────────────────
bpy.ops.wm.save_as_mainfile(filepath=OUTPUT_PATH)
print(f"[blender_export] Scene saved: {OUTPUT_PATH}")
'''


def _build_scene_script(
    positions: list[list[float]],
    edges: list[tuple[int, int]],
    false_edges: set[tuple[int, int]],
    node_colors: list[tuple[float, float, float]],
    output_path: str,
    node_radius: float,
    edge_radius: float,
    true_edge_color: tuple[float, float, float],
    false_edge_color: tuple[float, float, float],
    background_color: tuple[float, float, float],
    samples: int,
    resolution: tuple[int, int],
    key_light_size_factor: float,
    fill_light_ratio: float,
    world_background_strength: float,
) -> str:
    """Return a self-contained Blender Python script with graph data embedded."""
    preamble = (
        f"POSITIONS = {positions!r}\n"
        f"EDGES = {edges!r}\n"
        f"FALSE_EDGES = {false_edges!r}\n"
        f"NODE_COLORS = {node_colors!r}\n"
        f"OUTPUT_PATH = {output_path!r}\n"
        f"NODE_RADIUS = {node_radius!r}\n"
        f"EDGE_RADIUS = {edge_radius!r}\n"
        f"TRUE_EDGE_COLOR = {true_edge_color!r}\n"
        f"FALSE_EDGE_COLOR = {false_edge_color!r}\n"
        f"BACKGROUND_COLOR = {background_color!r}\n"
        f"SAMPLES = {samples!r}\n"
        f"RESOLUTION = {resolution!r}\n"
        f"KEY_LIGHT_SIZE_FACTOR = {key_light_size_factor!r}\n"
        f"FILL_LIGHT_RATIO = {fill_light_ratio!r}\n"
        f"WORLD_BACKGROUND_STRENGTH = {world_background_strength!r}\n"
    )
    return preamble + _SCENE_TEMPLATE


def export_to_blender(
    sg: SpatialGraph,
    output_path: str | Path = "scene.blend",
    *,
    blender_executable: str | Path | None = None,
    node_radius: float | None = None,
    edge_radius: float | None = None,
    true_edge_color: tuple[float, float, float] = (0.5, 0.5, 0.5),
    false_edge_color: tuple[float, float, float] = (0.85, 0.15, 0.15),
    background_color: tuple[float, float, float] = (0.12, 0.12, 0.12),
    node_colormap: str = "plasma",
    node_color_values: np.ndarray | None = None,
    node_color_invert: bool = False,
    node_color_rgb: list[tuple[float, float, float]] | None = None,
    samples: int = 128,
    resolution: tuple[int, int] = (2560, 1440),
    key_light_size_factor: float = 4.0,
    fill_light_ratio: float = 0.42,
    world_background_strength: float = 0.4,
) -> Path:
    """Export a SpatialGraph to a Blender scene file ready for Cycles rendering.

    Requires Blender ≥ 3.6 installed as a standalone application. Auto-detects
    the executable from common install paths, the ``BLENDER_PATH`` environment
    variable, or a PATH lookup. GPU is selected automatically at export time:
    OPTIX → CUDA → METAL → HIP → ONEAPI → CPU (silent fallback).

    Node and edge radii auto-scale with graph density when not provided.
    Node colors default to node degree via ``node_colormap``; pass
    ``node_color_values`` for any per-node scalar, or ``node_color_rgb`` for
    fully pre-computed ``(r, g, b)`` tuples.

    Parameters
    ----------
    sg : SpatialGraph
        Graph to export. Must have ``positions`` set (2-D or 3-D).
    output_path : str or Path
        Destination ``.blend`` file. Parent directories are created automatically.
    blender_executable : str or Path, optional
        Path to the Blender binary. Auto-detected when None.
    node_radius : float, optional
        Node sphere radius. Defaults to ``0.10 × spacing / n^(1/dim)``.
    edge_radius : float, optional
        Edge tube radius. Defaults to ``0.25 × node_radius``.
    true_edge_color : tuple of float
        RGB color for real edges, each component in [0, 1].
    false_edge_color : tuple of float
        RGB color for false/noise edges, each component in [0, 1].
    background_color : tuple of float
        RGB world background color.
    node_colormap : str
        Matplotlib colormap name for coloring nodes by scalar value.
    node_color_values : np.ndarray, optional
        Per-node scalar array mapped through ``node_colormap``. Defaults to node degree.
    node_color_invert : bool
        Invert the colormap direction.
    node_color_rgb : list of tuple, optional
        Pre-computed ``(r, g, b)`` per node. Bypasses colormap entirely.
    samples : int
        Cycles sample count (higher → less noise, longer render).
    resolution : tuple of int
        Render resolution in pixels as ``(width, height)``.
    key_light_size_factor : float
        Key area light size as a multiple of scene radius.
    fill_light_ratio : float
        Fill light energy as a fraction of key energy.
    world_background_strength : float
        World ambient light contribution.

    Returns
    -------
    Path
        Resolved absolute path to the saved ``.blend`` file.

    Raises
    ------
    BlenderNotFoundError
        If Blender cannot be found. Install from https://www.blender.org or set
        the ``BLENDER_PATH`` environment variable.
    BlenderExportError
        If the Blender subprocess exits with a non-zero return code.
    ValueError
        If ``sg.positions`` is None or has unsupported dimensionality.
    """
    blender = _find_blender(blender_executable)
    output_path = Path(output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    positions, edges, false_edges = _serialize_graph(sg)

    auto_node_r, auto_edge_r = _auto_radii(sg)
    node_radius = node_radius if node_radius is not None else auto_node_r
    edge_radius = edge_radius if edge_radius is not None else auto_edge_r

    if node_color_rgb is not None:
        if len(node_color_rgb) != len(positions):
            raise ValueError(
                "node_color_rgb must contain one RGB tuple per node; "
                f"got {len(node_color_rgb)} colors for {len(positions)} nodes"
            )
        node_colors = [tuple(float(c) for c in rgb[:3]) for rgb in node_color_rgb]
    elif node_color_values is not None:
        values = np.asarray(node_color_values, dtype=float).reshape(-1)
        if len(values) != len(positions):
            raise ValueError(
                "node_color_values must contain one scalar per node; "
                f"got {len(values)} values for {len(positions)} nodes"
            )
        node_colors = _compute_node_colors(values, node_colormap, invert=node_color_invert)
    else:
        values = np.asarray(sg.adjacency_matrix.sum(axis=1)).flatten()
        node_colors = _compute_node_colors(values, node_colormap, invert=node_color_invert)

    script = _build_scene_script(
        positions=positions,
        edges=edges,
        false_edges=false_edges,
        node_colors=node_colors,
        output_path=str(output_path),
        node_radius=node_radius,
        edge_radius=edge_radius,
        true_edge_color=true_edge_color,
        false_edge_color=false_edge_color,
        background_color=background_color,
        samples=samples,
        resolution=resolution,
        key_light_size_factor=key_light_size_factor,
        fill_light_ratio=fill_light_ratio,
        world_background_strength=world_background_strength,
    )

    tmp = tempfile.NamedTemporaryFile(
        mode="w", suffix=".py", delete=False, encoding="utf-8"
    )
    try:
        tmp.write(script)
        tmp.close()
        result = subprocess.run(
            [str(blender), "--background", "--python", tmp.name],
            capture_output=True,
        )
        if result.returncode != 0:
            raise BlenderExportError(
                f"Blender exited with code {result.returncode}:\n"
                + result.stderr.decode("utf-8", errors="replace")
            )
    finally:
        Path(tmp.name).unlink(missing_ok=True)

    return output_path

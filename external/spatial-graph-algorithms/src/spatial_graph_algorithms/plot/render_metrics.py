"""Headless Blender render with performance metrics capture."""

from __future__ import annotations

import re
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from .blender import _find_blender


@dataclass
class RenderMetrics:
    """Timing and hardware metadata for one Blender headless render.

    Attributes
    ----------
    blend_file : Path
        Path to the ``.blend`` file that was rendered.
    output_file : Path
        Path to the PNG output (Blender appends the frame number).
    output_size_kb : float
        File size of the output PNG in kilobytes.
    wall_time_s : float
        Python-measured wall-clock time in seconds (includes Blender startup).
    blender_render_time_s : float or None
        Blender's own reported render time; None if not parsed from log output.
    blender_version : str
        Blender version string extracted from process output.
    device : str
        Compute device used: ``"CPU"``, ``"CUDA"``, ``"OPTIX"``, ``"METAL"``, etc.
    n_nodes : int
        Graph node count (informational; not used by Blender itself).
    n_edges : int
        Graph edge count (informational; not used by Blender itself).
    resolution : tuple of int
        Render resolution as ``(width, height)``.
    samples : int
        Cycles sample count used for the render.
    """

    blend_file: Path
    output_file: Path
    output_size_kb: float
    wall_time_s: float
    blender_render_time_s: float | None
    blender_version: str
    device: str
    n_nodes: int
    n_edges: int
    resolution: tuple[int, int]
    samples: int

    def summary(self) -> str:
        """Return a one-line human-readable summary of render performance."""
        t = self.blender_render_time_s or self.wall_time_s
        m, s = divmod(t, 60)
        res = f"{self.resolution[0]}×{self.resolution[1]}" if self.resolution != (0, 0) else "?"
        return (
            f"render={int(m):02d}:{s:05.2f}  wall={self.wall_time_s:.1f}s  "
            f"device={self.device}  nodes={self.n_nodes}  edges={self.n_edges}  "
            f"res={res}@{self.samples}spp  "
            f"size={self.output_size_kb:.0f}KB  "
            f"blender={self.blender_version}"
        )

    @property
    def pixels_per_second(self) -> float | None:
        """Throughput in pixels/second during the render (excludes startup)."""
        t = self.blender_render_time_s
        if t and t > 0 and self.resolution != (0, 0):
            return (self.resolution[0] * self.resolution[1]) / t
        return None

    @property
    def samples_per_second(self) -> float | None:
        """Sample-pixels per second — normalises across resolution × sample count."""
        t = self.blender_render_time_s
        if t and t > 0 and self.resolution != (0, 0) and self.samples:
            return (self.resolution[0] * self.resolution[1] * self.samples) / t
        return None


# GPU preferences are per-user and not stored in .blend files, so they must be
# re-applied in every fresh Blender session.  This script runs via --python
# before Blender's built-in --render-frame, which handles file writing reliably.
_GPU_SETUP_SCRIPT = """\
import bpy
prefs = bpy.context.preferences.addons["cycles"].preferences
for _dtype in ("OPTIX", "CUDA", "METAL", "HIP", "ONEAPI"):
    try:
        prefs.compute_device_type = _dtype
        prefs.refresh_devices()
        _gpus = [d for d in prefs.devices if d.type != "CPU"]
        if _gpus:
            for d in prefs.devices:
                d.use = True
            bpy.context.scene.cycles.device = "GPU"
            print(f"[blender_export] Using GPU ({_dtype}): {[d.name for d in _gpus]}")
            break
        prefs.compute_device_type = "NONE"
    except Exception as _exc:
        print(f"[blender_export] {_dtype} unavailable: {_exc}")
        prefs.compute_device_type = "NONE"
else:
    bpy.context.scene.cycles.device = "CPU"
    print("[blender_export] Using CPU render")
"""


def headless_render(
    blend_path: str | Path,
    output_stem: str | Path,
    *,
    frame: int = 1,
    blender_executable: str | Path | None = None,
    n_nodes: int = 0,
    n_edges: int = 0,
    resolution: tuple[int, int] = (0, 0),
    samples: int = 0,
) -> RenderMetrics:
    """Run a headless Blender render and return timing and device metadata.

    GPU preferences are re-applied at render time (they are per-user, not stored
    in the ``.blend`` file), so the fastest available device is always used.

    Parameters
    ----------
    blend_path : str or Path
        Path to the ``.blend`` file produced by :func:`export_to_blender`.
    output_stem : str or Path
        Stem for the output PNG. Blender appends the zero-padded frame number,
        e.g. ``"renders/scene"`` → ``"renders/scene0001.png"``.
    frame : int
        Frame number to render (default 1).
    blender_executable : str or Path, optional
        Override path to the Blender binary; auto-detected when None.
    n_nodes : int
        Graph node count to embed in :class:`RenderMetrics` (not used by Blender).
    n_edges : int
        Graph edge count to embed in :class:`RenderMetrics` (not used by Blender).
    resolution : tuple of int
        Render resolution to embed in :class:`RenderMetrics` (not used by Blender).
    samples : int
        Sample count to embed in :class:`RenderMetrics` (not used by Blender).

    Returns
    -------
    RenderMetrics
        Dataclass with timing, device, and file-size information.

    Raises
    ------
    RuntimeError
        If Blender exits with a non-zero code and produces no output file.
    BlenderNotFoundError
        If Blender cannot be located. See :func:`check_blender`.
    """
    blender = _find_blender(blender_executable)
    blend_path = Path(blend_path).resolve()
    output_stem = Path(output_stem).resolve()
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    output_file = Path(str(output_stem) + f"{frame:04d}.png")
    output_file.unlink(missing_ok=True)

    tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False,
                                      encoding="utf-8")
    try:
        tmp.write(_GPU_SETUP_SCRIPT)
        tmp.close()
        # --python runs before --render-frame, so GPU prefs are set before render.
        cmd = [
            str(blender), "--background", str(blend_path),
            "--python", tmp.name,
            "--render-output", str(output_stem),
            "--render-format", "PNG",
            "--render-frame", str(frame),
        ]
        t0 = time.perf_counter()
        result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                                errors="replace")
        wall_time = time.perf_counter() - t0
    finally:
        Path(tmp.name).unlink(missing_ok=True)

    # Blender writes most output to stderr on Linux
    log = result.stdout + "\n" + result.stderr

    # "Time: MM:SS.ss (Saving: MM:SS.ss)"
    blender_time: float | None = None
    tm = re.search(r'\bTime:\s+(\d+):(\d+\.\d+)', log)
    if tm:
        blender_time = int(tm.group(1)) * 60 + float(tm.group(2))

    # Device from our injected log line: "[blender_export] Using GPU (OPTIX): ..."
    device = "CPU"
    dm = re.search(r'\[blender_export\] Using GPU \((\w+)\)', log)
    if dm:
        device = dm.group(1)

    # Blender version: "Blender 5.1.2"
    version = ""
    vm = re.search(r'Blender (\d+\.\d+\S*)', log)
    if vm:
        version = vm.group(1)

    size_kb = output_file.stat().st_size / 1024 if output_file.exists() else 0.0

    if result.returncode != 0:
        raise RuntimeError(
            f"Blender exited {result.returncode}.\n"
            + log[-2000:]
        )

    return RenderMetrics(
        blend_file=blend_path,
        output_file=output_file,
        output_size_kb=size_kb,
        wall_time_s=wall_time,
        blender_render_time_s=blender_time,
        blender_version=version,
        device=device,
        n_nodes=n_nodes,
        n_edges=n_edges,
        resolution=resolution,
        samples=samples,
    )

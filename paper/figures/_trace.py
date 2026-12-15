"""Run a figure script and record every file it reads (Python audit hook on "open") to $PAPER_OUT_DIR/inputs.txt;
with PAPER_AUTO_SOURCE_DATA=1 it also writes per-panel CSVs of every plotted artist (paper/figures/_harness.py).

    paper/figures/_trace.py <script.py> [args...]     (used by paper/build_final.py)
"""
import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
seen = set()


def hook(event, args):
    if event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
        mode = args[1] if len(args) > 1 and isinstance(args[1], str) else "r"
        if any(c in mode for c in "wax+"):
            return
        try:
            p = Path(os.fsdecode(args[0])).resolve()
        except Exception:
            return
        if p.is_file() and ROOT in p.parents and p.suffix not in (".py", ".pyc", ".so") and ".venv" not in p.parts:
            seen.add(str(p.relative_to(ROOT)))


script = sys.argv[1]
sys.argv = sys.argv[1:]
sys.path.insert(0, str(Path(script).resolve().parent))
sys.addaudithook(hook)
if os.environ.get("PAPER_AUTO_SOURCE_DATA") == "1":   # per-panel CSVs for scripts that write none themselves
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.figure import Figure
    from _harness import export_source_data
    _done, _savefig = set(), Figure.savefig

    def _save(fig, fname, *a, **k):
        if id(fig) not in _done and isinstance(fname, (str, os.PathLike)):
            _done.add(id(fig))
            export_source_data(fig, Path(fname).stem.replace("_print", ""), Path(os.environ.get("PAPER_OUT_DIR", ".")) / "source_data")
        return _savefig(fig, fname, *a, **k)
    Figure.savefig = _save
try:
    runpy.run_path(script, run_name="__main__")
finally:
    out = Path(os.environ.get("PAPER_OUT_DIR", "."))
    outdir = str(out.resolve().relative_to(ROOT)) if ROOT in out.resolve().parents else None
    keep = sorted(s for s in seen if not (outdir and s.startswith(outdir + "/")))
    (out / "inputs.txt").write_text("\n".join(keep) + "\n")
    mods = set()
    for m in list(sys.modules.values()):
        f = getattr(m, "__file__", None)
        if f:
            fp = Path(f).resolve()
            if ROOT in fp.parents and ".venv" not in fp.parts and "external" not in fp.relative_to(ROOT).parts[:1]:
                mods.add(str(fp.relative_to(ROOT)))
    mods.add(str(Path(script).resolve().relative_to(ROOT)))
    (out / "modules.txt").write_text("\n".join(sorted(mods)) + "\n")

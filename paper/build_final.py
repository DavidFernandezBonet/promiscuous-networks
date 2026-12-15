"""Rebuild exactly the figures that are in the paper (the picked versions) and check them against the committed files.

The one list of final figures is paper/final_figures.csv (scripts/manuscript_sync_figures.py reads it too).
Kinds:  computed = plotted from processed data by a script;  overlay = David's May artwork (vector PDF) with text/letters
reset by a script;  static = May figure used as is (no code in this repo).

    .venv/bin/python paper/build_final.py                 # all; outputs in paper/out/final/<id>/, report paper/out/final/report.md
    .venv/bin/python paper/build_final.py --only Fig4,Fig7 --out /tmp/x

Each script runs at nice 19 with at most 8 threads and PAPER_OUT_DIR=<out>/<id>, which redirects every file it writes
(figure, numbers, source-data CSVs) away from runs/. The check renders the new and the committed PDF (or PNG) at 150 dpi
and compares pixels; text and CSV files written next to the figure are compared with same-named committed files
(numbers to rtol 1e-6), and every table (numbers file, per-panel CSV) with the committed reference in
paper/source_data/final/<id>/ (gzipped; write it with --update-reference). Every file a script reads is listed in <out>/<id>/inputs.txt (paper/figures/_trace.py). Exit 1 if a figure fails to build or differs.
"""
import argparse
import csv
import gzip
import hashlib
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pymupdf as fz

ROOT = Path(__file__).resolve().parents[1]
REG = ROOT / "paper/final_figures.csv"
PY = str(ROOT / ".venv/bin/python") if (ROOT / ".venv/bin/python").exists() else sys.executable


def noarial_config(out):
    """A matplotlib config dir in which Arial/Helvetica/Liberation Sans are hidden, so matplotlib falls back to DejaVu Sans.
    Rows with fonts=dejavu in final_figures.csv were made on a machine without Arial (references up to 25 Nov)."""
    d = Path.home() / ".cache" / "promiscuity_paper" / "mplconfig_noarial"   # outside the repo, so the input trace ignores it
    if not list(d.glob("fontlist*.json")):
        d.mkdir(parents=True, exist_ok=True)
        subprocess.check_call([PY, "-c", "import matplotlib.font_manager"], env=dict(os.environ, MPLCONFIGDIR=str(d)))
        import json
        f = next(d.glob("fontlist*.json")); j = json.loads(f.read_text())
        j["ttflist"] = [x for x in j["ttflist"] if not any(k in x["name"] for k in ("Arial", "Helvetica", "Liberation Sans"))]
        f.write_text(json.dumps(j))
    return str(d)


def arial_available():
    from matplotlib import font_manager as fm
    return any(k in f.name for f in fm.fontManager.ttflist for k in ("Arial", "Liberation Sans"))


def registry():
    return list(csv.DictReader(open(REG)))


def render(p, dpi=150):
    if p.suffix == ".pdf":
        doc = fz.open(p); pm = doc[0].get_pixmap(dpi=dpi)
    else:
        pm = fz.Pixmap(str(p))
        if pm.alpha:
            pm = fz.Pixmap(pm, 0)
    return np.frombuffer(pm.samples, np.uint8).reshape(pm.h, pm.w, pm.n)


def pixel_diff(a, b):
    A, B = render(a), render(b)
    if A.shape != B.shape:
        return None, f"size {A.shape[:2]} vs {B.shape[:2]}"
    d = (np.abs(A.astype(int) - B.astype(int)).max(axis=2) > 8).mean()
    return d, f"{100 * d:.3f}% pixels differ"


def read_text(p):
    return gzip.decompress(p.read_bytes()).decode() if p.suffix == ".gz" else p.read_text()


def same_table(a, b):
    ta, tb = read_text(a), read_text(b)
    if ta == tb:
        return True
    if not a.name.endswith(".csv"):
        return False
    A, B = list(csv.reader(ta.splitlines())), list(csv.reader(tb.splitlines()))
    if len(A) != len(B):
        return False
    for ra, rb in zip(A, B):
        if len(ra) != len(rb):
            return False
        for x, y in zip(ra, rb):
            if x == y:
                continue
            try:
                if not np.isclose(float(x), float(y), rtol=1e-6, atol=1e-12):
                    return False
            except ValueError:
                return False
    return True


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "paper/out/final"))
    ap.add_argument("--only", default="")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--update-reference", action="store_true",
                    help="maintainers, after a deliberate change: copy the new tables to paper/source_data/final/<id>/")
    ap.add_argument("--tol", type=float, default=0.001, help="max fraction of differing pixels (default 0.1%%)")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    jobs = min(a.jobs, 8)
    rows = [r for r in registry() if not a.only or r["id"] in a.only.split(",")]
    for c in csv.DictReader(open(ROOT / "paper/cache/CACHE_MAP.csv")):   # git-ignored inputs, restored from paper/cache/
        dst = ROOT / c["original_path"]
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(ROOT / "paper/cache" / c["cache_file"], dst)
            print("restored", c["original_path"])
        elif sha(dst) != c["sha256"]:
            print("WARNING local file differs from paper/cache:", c["original_path"])
    report, ok_all, t0 = [], True, time.time()
    for r in rows:
        d = out / r["id"]; shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
        committed = ROOT / r["committed"]
        if r["kind"] == "static":
            if not committed.exists():
                report.append((r, "MISSING", f"static file not found: {r['committed']}", 0)); ok_all = False; continue
            shutil.copy2(committed, d / committed.name)
            report.append((r, "static", f"copied; sha256 {sha(committed)[:12]}", 0)); continue
        env = dict(os.environ, PYTHONPATH=str(ROOT), MPLBACKEND="Agg", PAPER_OUT_DIR=str(d),
                   PAPER_AUTO_SOURCE_DATA="1" if r.get("auto_source_data") == "yes" else "0")
        if r.get("fonts") == "dejavu":                 # reference made without Arial: hide it
            env["MPLCONFIGDIR"] = noarial_config(out)
        elif r.get("fonts") == "arial" and not arial_available():
            print(f"WARNING {r['id']}: needs Arial or Liberation Sans (metric-compatible); not found, pixels will differ")
        for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
            env[v] = str(jobs)
        args = r["args"].replace("{out}", str(d)).split() if r["args"] else []
        t1 = time.time()
        with open(d / "log.txt", "w") as fh:
            rc = subprocess.call(["nice", "-n", "19", PY, str(ROOT / "paper/figures/_trace.py"), str(ROOT / r["script"])] + args, cwd=ROOT, env=env,
                                 stdout=fh, stderr=subprocess.STDOUT)
        dt = time.time() - t1
        new = d / (r["stem"] + committed.suffix)
        if rc != 0 or not new.exists():
            report.append((r, "FAIL", f"exit {rc}; {new.name} {'missing' if not new.exists() else ''} (see {d}/log.txt)", dt))
            ok_all = False; continue
        frac, msg = pixel_diff(new, committed)
        tables = [p for p in d.rglob("*") if p.suffix in (".csv", ".txt") and p.name not in ("log.txt", "inputs.txt", "modules.txt")]
        ref = ROOT / "paper/source_data/final" / r["id"]
        if a.update_reference:
            shutil.rmtree(ref, ignore_errors=True)
            for p in tables:
                q = ref / (str(p.relative_to(d)) + ".gz"); q.parent.mkdir(parents=True, exist_ok=True)
                q.write_bytes(gzip.compress(p.read_bytes(), mtime=0))
        cmp_ = [(p, ref / (str(p.relative_to(d)) + ".gz")) for p in tables]
        cmp_ += [(p, committed.parent / p.name) for p in tables if (committed.parent / p.name).exists()]
        missing_ref = [p.name for p, q in cmp_ if not q.exists()]
        cmp_ = [(p, q) for p, q in cmp_ if q.exists()]
        bad = [p.name for p, q in cmp_ if not same_table(p, q)] + [f"{n} (no reference)" for n in missing_ref]
        good = frac is not None and frac <= a.tol and not bad
        ok_all &= good
        msg += f"; {len(cmp_) - len(bad)}/{len(cmp_)} numbers/CSV files identical" + (f" (DIFF: {', '.join(bad)})" if bad else "")
        msg += f"; {len(tables)} tables written"
        report.append((r, "PASS" if good else "DIFF", msg, dt))
    lines = [f"# Final figures: rebuild check ({time.strftime('%Y-%m-%d %H:%M')}, {time.time() - t0:.0f} s)", "",
             "| Figure | Pick | Kind | Result | Detail | Time (s) |", "|---|---|---|---|---|---|"]
    lines += [f"| {r['id']} | {r['pick']} | {r['kind']} | {s} | {m} | {dt:.0f} |" for r, s, m, dt in report]
    (out / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("PASS" if ok_all else "FAIL")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()

"""Run a figure script or a deck builder and list every plotted marker that falls outside its axes, where nobody sees it.

    python deck/tools/run_with_marker_check.py deck/build_student_deck.py self

Only looks at the figures while they are saved; the script's own output does not change. A line counts as markers when it
has at most MAX_POINTS points and a marker shape. A zoomed plot may leave points out on purpose: read each finding.
"""
import runpy
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.figure as mf
import numpy as np

MAX_POINTS = 6
found = []
save = mf.Figure.savefig


def savefig(self, fname, *a, **k):
    for ax in self.axes:
        (x0, x1), (y0, y1) = sorted(ax.get_xlim()), sorted(ax.get_ylim())
        for ln in ax.get_lines():
            if ln.get_marker() in (None, "", " ", "None", "none") or ln.get_transform() != ax.transData:
                continue
            x, y = (np.ma.filled(np.ma.asarray(v, float), np.nan) for v in (ln.get_xdata(orig=False), ln.get_ydata(orig=False)))
            if not 0 < len(x) <= MAX_POINTS:
                continue
            tx, ty = 1e-6 * (x1 - x0), 1e-6 * (y1 - y0)
            out = [(round(float(p), 2), round(float(q), 2)) for p, q in zip(x, y)
                   if np.isfinite(p) and np.isfinite(q) and not (x0 - tx <= p <= x1 + tx and y0 - ty <= q <= y1 + ty)]
            if out:
                found.append((Path(str(fname)).name, str(ln.get_label())[:60], out))
    return save(self, fname, *a, **k)


mf.Figure.savefig = savefig
sys.argv = sys.argv[1:]
sys.path.insert(0, str(Path(sys.argv[0]).resolve().parent))
try:
    runpy.run_path(sys.argv[0], run_name="__main__")
finally:
    print(f"MARKERS outside their axes: {len(found)}")
    for f in found:
        print("MARKER", *f)

#!/usr/bin/env python3
"""SVG figures of the Database section of the website (docs/src/images/database/).

    geometry.svg     airfoil, computational domain and mesh around the leading and trailing edges
    conditions.svg   the 280 flow conditions in the (Mach, angle of attack) plane, by sampling set
    cp.svg           C_p on the upper and lower surfaces of three TRAINING conditions (the cases of the 3D animation)

Inputs: the data of the figures of the paper (folder fig/ of the Overleaf project: geometry/*.dat and
sampling/cases_batch*.dat) and the Kaggle data (train.csv, airfoil_coordinates.csv). Only training conditions may be
shown on the website: never use test cases here.
Only the Python standard library is needed.
    python3 docs/_scripts/database_figures.py <paper fig dir> <kaggle data dir>
"""
import argparse
import csv
import math
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "src" / "images" / "database"
FONT = '-apple-system, &quot;Segoe UI&quot;, Roboto, Helvetica, Arial, sans-serif'
INK, SOFT, LINE, GRID = "#14161a", "#4a4f57", "#9aa0a8", "#e3e5e0"
BLUE, ORANGE, GREEN, RED = "#2f6fd6", "#e8650a", "#2e9d6b", "#c0392b"
CASES = [(146, "Subsonic"), (101, "Transonic"), (0, "Supersonic")]   # Kaggle training cases (see build_airfoil.py)
GAMMA = 1.4


def fmt(v):
    return f"{v:.2f}".rstrip("0").rstrip(".")


class SVG:
    def __init__(self, w, h):
        self.w, self.h, self.items, self.nclip = w, h, [], 0

    def add(self, s):
        self.items.append(s)

    def text(self, x, y, s, size=13, anchor="middle", color=INK, weight=None, extra=""):
        w = f' font-weight="{weight}"' if weight else ""
        self.add(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" fill="{color}"{w}{extra}>{s}</text>')

    def clip(self, x, y, w, h):
        self.nclip += 1
        self.add(f'<clipPath id="c{self.nclip}"><rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}"/></clipPath>')
        return f"c{self.nclip}"

    def save(self, path):
        head = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" font-family="{FONT}">\n'
                '<defs><marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
                f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{SOFT}"/></marker></defs>\n')
        path.write_text(head + "\n".join(self.items) + "\n</svg>\n", encoding="utf-8")
        print(path, path.stat().st_size // 1024, "KB")


class Axes:
    """Rectangle (x, y, w, h) in pixels showing xlim x ylim (y up)."""

    def __init__(self, svg, x, y, w, h, xlim, ylim):
        self.s, self.x, self.y, self.w, self.h, self.xlim, self.ylim = svg, x, y, w, h, xlim, ylim

    def px(self, X, Y):
        (a, b), (c, d) = self.xlim, self.ylim
        return self.x + (X - a) / (b - a) * self.w, self.y + self.h - (Y - c) / (d - c) * self.h

    def path(self, pts):
        # points closer than half a pixel to the last kept one are dropped (smaller files, same drawing)
        out = []
        for X, Y in pts:
            u, v = self.px(X, Y)
            if not out or abs(u - out[-1][0]) + abs(v - out[-1][1]) > 0.5:
                out.append((u, v))
        if len(out) > 1 and out[-1] != (u, v):
            out.append((u, v))
        return "M" + " L".join(f"{u:.1f},{v:.1f}" for u, v in out)

    def frame(self, xticks=(), yticks=(), xlabel=None, ylabel=None, grid=True, ylabels=None):
        s = self.s
        for t in xticks:
            u, _ = self.px(t, self.ylim[0])
            if grid:
                s.add(f'<line x1="{u:.1f}" y1="{self.y}" x2="{u:.1f}" y2="{self.y + self.h}" stroke="{GRID}"/>')
            s.text(u, self.y + self.h + 16, fmt(t), 11.5, color=SOFT)
        for i, t in enumerate(yticks):
            _, v = self.px(self.xlim[0], t)
            if grid:
                s.add(f'<line x1="{self.x}" y1="{v:.1f}" x2="{self.x + self.w}" y2="{v:.1f}" stroke="{GRID}"/>')
            s.text(self.x - 7, v + 4, ylabels[i] if ylabels else fmt(t), 11.5, "end", SOFT)
        s.add(f'<rect x="{self.x}" y="{self.y}" width="{self.w}" height="{self.h}" fill="none" stroke="{LINE}"/>')
        if xlabel:
            s.text(self.x + self.w / 2, self.y + self.h + 36, xlabel, 13)
        if ylabel:
            s.text(self.x - 40, self.y + self.h / 2, ylabel, 13,
                   extra=f' transform="rotate(-90 {self.x - 40:.1f} {self.y + self.h / 2:.1f})"')


def table(path, cols=2):
    rows = []
    for line in Path(path).read_text().splitlines()[1:]:
        p = line.split()
        rows.append([float(v) for v in p[:cols]] if p else None)   # None: blank line (new polyline)
    return rows


def polylines(path):
    out, cur = [], []
    for r in table(path):
        if r is None:
            if cur:
                out.append(cur)
            cur = []
        else:
            cur.append(r)
    if cur:
        out.append(cur)
    return out


def arrow(svg, x1, y1, x2, y2):
    svg.add(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{SOFT}" stroke-width="1.2" '
            'marker-end="url(#arr)"/>')


def dim(svg, x1, y, x2, label):
    svg.add(f'<line x1="{x1:.1f}" y1="{y:.1f}" x2="{x2:.1f}" y2="{y:.1f}" stroke="{SOFT}" stroke-width="1.2" '
            'marker-start="url(#arr)" marker-end="url(#arr)"/>')
    svg.text((x1 + x2) / 2, y - 6, label, 12, color=SOFT)


# --------------------------------------------------------------------------------------------- geometry and mesh
def geometry(fig):
    g = fig / "geometry"
    s = SVG(860, 625)
    prof = [r for r in table(g / "profile.dat") if r]
    # (a) computational domain (equal axes)
    a = Axes(s, 52, 30, 210, 210, (-1.55, 2.25), (-1.9, 1.9))
    cx, cy = a.px(0.3461, 0)
    r = 1.7304 / 3.8 * 210
    s.add(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="#f2f8f4" stroke="{GREEN}" stroke-width="2"/>')
    s.add(f'<path d="{a.path(prof)} z" fill="{INK}" stroke="{INK}" stroke-width="1.5"/>')
    u0, v0 = a.px(-1.3843, -0.33); u1, _ = a.px(-0.1714, 0); u2, _ = a.px(0.1747, 0); u3, _ = a.px(2.0765, 0)
    dim(s, u0, v0, u1, "3.5 c"); dim(s, u2, v0, u3, "5.5 c")
    s.text(cx, cy + r + 18, "far field (R = 5.05 c)", 12, color=GREEN)
    s.text(a.x + a.w / 2, 16, "Computational domain", 13, weight=600)
    # (b) airfoil, vertical scale x4
    b = Axes(s, 340, 62, 490, 490 * 0.036 / 0.39 * 4, (-0.195, 0.195), (-0.018, 0.018))
    s.add(f'<path d="{b.path(prof)} z" fill="#e6e8ec" stroke="{INK}" stroke-width="1.4"/>')
    l, m = b.px(-0.1714, 0), b.px(0.1747, 0)
    s.add(f'<line x1="{l[0]:.1f}" y1="{l[1]:.1f}" x2="{m[0]:.1f}" y2="{m[1]:.1f}" stroke="{LINE}" stroke-dasharray="4 3"/>')
    s.text(l[0] - 8, l[1] + 4, "LE", 12, "end", SOFT); s.text(m[0] + 8, m[1] + 4, "TE", 12, "start", SOFT)
    u, v = b.px(0, 0.0075); _, w = b.px(0, -0.0075)
    s.add(f'<line x1="{u:.1f}" y1="{v:.1f}" x2="{u:.1f}" y2="{w:.1f}" stroke="{BLUE}" stroke-width="1.3" '
          'marker-start="url(#arr)" marker-end="url(#arr)"/>')
    s.text(u + 8, v - 12, "maximum thickness 4.3% of the chord", 12, "start", BLUE)
    _, vd = b.px(0, -0.0165)
    dim(s, l[0], vd + 8, b.px(0.17125, 0)[0], "c = 0.3425 m")
    s.text(b.x + b.w / 2, 16, "Airfoil (vertical scale ×4)", 13, weight=600)
    s.text(b.x + b.w / 2, 36, "symmetric, with sharp leading and trailing edges", 12, color=SOFT)
    # (c, d) mesh around the edges (mm from the edge, equal axes)
    for k, (name, xlim, title) in enumerate([("le", (-1.2, 3.2), "Mesh at the leading edge"),
                                              ("te", (-3.2, 1.2), "Mesh at the trailing edge")]):
        ax = Axes(s, 50 + k * 420, 300, 380, 380 * 2.8 / 4.4, xlim, (-1.4, 1.4))
        cid = s.clip(ax.x, ax.y, ax.w, ax.h)
        s.add(f'<g clip-path="url(#{cid})">')
        s.add(f'<rect x="{ax.x}" y="{ax.y}" width="{ax.w}" height="{ax.h}" fill="#fff"/>')
        s.add(f'<path d="{" ".join(ax.path(p) for p in polylines(g / f"mesh_{name}_tri.dat"))}" fill="none" '
              f'stroke="#a7acb3" stroke-width="0.45"/>')
        s.add(f'<path d="{" ".join(ax.path(p) + " z" for p in polylines(g / f"mesh_{name}_quad.dat"))}" '
              f'fill="#dbe7fb" stroke="{BLUE}" stroke-width="0.45"/>')
        s.add(f'<path d="{ax.path([r for r in table(g / f"profile_mm_{name}.dat") if r])} z" fill="#5d636c" '
              f'stroke="{INK}" stroke-width="0.8"/>')
        s.add("</g>")
        ax.frame(xticks=[t for t in range(-3, 4) if xlim[0] <= t <= xlim[1]], yticks=[-1, 0, 1], grid=False,
                 xlabel=f"distance to the {'leading' if name == 'le' else 'trailing'} edge (mm)",
                 ylabel="z (mm)" if k == 0 else None)
        s.text(ax.x + ax.w / 2, ax.y - 12, title, 13, weight=600)
    s.text(430, 615, "Blue: 5 layers of hexahedra on the wall (first height 0.0225 mm, growth ratio 1.4); grey: prisms.",
           12, color=SOFT)
    s.save(OUT / "geometry.svg")


# --------------------------------------------------------------------------------------------- flow conditions
def conditions(fig):
    s = SVG(860, 440)
    ax = Axes(s, 70, 66, 760, 304, (0.25, 1.55), (-0.25, 5.25))
    lo, hi = ax.px(0.8, 5.25), ax.px(1.1, -0.25)
    s.add(f'<rect x="{lo[0]:.1f}" y="{lo[1]:.1f}" width="{hi[0] - lo[0]:.1f}" height="{hi[1] - lo[1]:.1f}" fill="#fff4ea"/>')
    ax.frame(xticks=[0.4, 0.6, 0.8, 1.0, 1.2, 1.4], yticks=[0, 1, 2, 3, 4, 5],
             xlabel="Mach number M<tspan font-size=\"75%\" baseline-shift=\"sub\">∞</tspan>",
             ylabel="angle of attack α (°)")
    s.text((lo[0] + hi[0]) / 2, ax.y - 6, "transonic band", 11.5, color=ORANGE)
    sets = [("cases_batch0.dat", "Halton, full range (100)", BLUE, "circle"),
            ("cases_batch1.dat", "Halton, transonic band (80)", ORANGE, "square"),
            ("cases_batch2.dat", "selected candidates (100)", GREEN, "triangle")]

    def mark(u, v, kind, col):
        if kind == "circle":
            return f'<circle cx="{u:.1f}" cy="{v:.1f}" r="4" fill="{col}" fill-opacity="0.75" stroke="#fff" stroke-width="0.8"/>'
        if kind == "square":
            return (f'<rect x="{u - 3.6:.1f}" y="{v - 3.6:.1f}" width="7.2" height="7.2" fill="{col}" fill-opacity="0.8" '
                    'stroke="#fff" stroke-width="0.8"/>')
        return (f'<path d="M{u:.1f},{v - 5:.1f} L{u + 4.6:.1f},{v + 3.4:.1f} L{u - 4.6:.1f},{v + 3.4:.1f} z" fill="{col}" '
                'fill-opacity="0.8" stroke="#fff" stroke-width="0.8"/>')

    for k, (f, label, col, kind) in enumerate(sets):
        for M, A in table(fig / "sampling" / f):
            s.add(mark(*ax.px(M, A), kind, col))
        x = 110 + k * 250
        s.add(mark(x, 26, kind, col))
        s.text(x + 12, 30, label, 12.5, "start")
    s.save(OUT / "conditions.svg")


# --------------------------------------------------------------------------------------------- C_p distributions
def cp_figure(kaggle):
    xy = {}
    with open(kaggle / "airfoil_coordinates.csv") as f:
        for r in csv.DictReader(f):
            xy[int(r["point_id"])] = (float(r["x"]), float(r["y"]))
    xs = [p[0] for p in xy.values()]
    x0, c = min(xs), max(xs) - min(xs)
    want = {k for k, _ in CASES}
    data, cond = {k: {} for k in want}, {}
    with open(kaggle / "train.csv") as f:
        for r in csv.DictReader(f):
            k = int(r["case_id"])
            if k in want:
                data[k][int(r["point_id"])] = float(r["cp"])
                cond[k] = (float(r["mach"]), float(r["aoa"]))
    s = SVG(860, 330)
    for i, (k, name) in enumerate(CASES):
        M, A = cond[k]
        up = sorted(((xy[p][0] - x0) / c, v) for p, v in data[k].items() if xy[p][1] > 0)
        lw = sorted(((xy[p][0] - x0) / c, v) for p, v in data[k].items() if xy[p][1] < 0)
        inner = [v for x, v in up + lw if 0.005 < x < 0.995]              # range without the edge overshoots
        lo, hi = min(inner), max(inner)
        pad = 0.08 * (hi - lo)
        lo, hi = lo - pad, hi + pad
        # axis reversed (negative C_p up): plot -C_p
        ax = Axes(s, 62 + i * 272, 50, 222, 210, (0, 1), (-hi, -lo))
        step = 0.5 if hi - lo > 1.2 else 0.25 if hi - lo > 0.5 else 0.1
        ticks = [t * step for t in range(math.ceil(lo / step), math.floor(hi / step) + 1)]
        ax.frame(xticks=[0, 0.25, 0.5, 0.75, 1], yticks=[-t for t in ticks], ylabels=[fmt(t) for t in ticks],
                 xlabel="x / c", ylabel="C<tspan font-size=\"75%\" baseline-shift=\"sub\">p</tspan>" if i == 0 else None)
        cid = s.clip(ax.x, ax.y, ax.w, ax.h)
        if M < 1:
            cps = 2 / (GAMMA * M * M) * (((2 + (GAMMA - 1) * M * M) / (GAMMA + 1)) ** (GAMMA / (GAMMA - 1)) - 1)
            if lo < cps < hi:
                _, v = ax.px(0, -cps)
                s.add(f'<line x1="{ax.x}" y1="{v:.1f}" x2="{ax.x + ax.w}" y2="{v:.1f}" stroke="{SOFT}" stroke-dasharray="6 3 1.5 3"/>')
                s.text(ax.x + ax.w - 4, v - 5, "C<tspan font-size=\"75%\" baseline-shift=\"sub\">p</tspan>*", 11.5, "end", SOFT)
        for pts, col, dash in [(lw, ORANGE, ' stroke-dasharray="5 3"'), (up, BLUE, "")]:
            s.add(f'<path d="{ax.path([(x, -v) for x, v in pts])}" fill="none" stroke="{col}" stroke-width="1.8"{dash} '
                  f'clip-path="url(#{cid})"/>')
        s.text(ax.x + ax.w / 2, 22, f"{name}", 13, weight=600)
        s.text(ax.x + ax.w / 2, 39, f"M<tspan font-size=\"75%\" baseline-shift=\"sub\">∞</tspan> = {M:.2f}, α = {A:.1f}°",
               12, color=SOFT)
    for k, (label, col, dash) in enumerate([("upper surface", BLUE, ""), ("lower surface", ORANGE, ' stroke-dasharray="5 3"')]):
        x = 330 + k * 150
        s.add(f'<line x1="{x}" y1="318" x2="{x + 26}" y2="318" stroke="{col}" stroke-width="1.8"{dash}/>')
        s.text(x + 32, 322, label, 12.5, "start")
    s.save(OUT / "cp.svg")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fig", type=Path, help="fig/ folder of the paper")
    ap.add_argument("kaggle", type=Path, help="folder with train.csv and airfoil_coordinates.csv")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    geometry(a.fig)
    conditions(a.fig)
    cp_figure(a.kaggle)


if __name__ == "__main__":
    main()

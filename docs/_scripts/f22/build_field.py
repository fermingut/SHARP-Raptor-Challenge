#!/usr/bin/env python3
"""Pressure field around the airfoil for the 3D animation of the website (training conditions only).

Inputs (raw little-endian float64, extracted from the volume database CADGroup_4_stage_1.h5 (rans5) with h5dump):
    field_xyz.bin          /DATASET/xyz (N x 3; mid-span plane, z vertical)
    field_p_<k>.bin        /DATASET/FIELDS/AugState_PressureEffective/value[:, k]   (N), one per case
and airfoil.json (build_airfoil.py), whose cases must be the same, in the same order, as --cases.
    h5dump -d /DATASET/xyz -b LE -o field_xyz.bin CADGroup_4_stage_1.h5
    h5dump -d /DATASET/FIELDS/AugState_PressureEffective/value -s "0,<k>" -c "<N>,1" -b LE -o field_p_<k>.bin ...

For each case, C_p = (p - p_inf) / (0.5 gamma p_inf M^2), with p_inf the median pressure upstream (x < LE - 2.5 c),
is interpolated on a regular grid around the airfoil and drawn with the colour map of the website (no iso-lines:
the piecewise-linear interpolation of the cell values makes them look noisy);
the inside of the airfoil is transparent and the image fades out towards its borders.
Output: field.json with, per case, a WebP image (base64) and its extent in airfoil coordinates.

Needs numpy, scipy, matplotlib and Pillow.   Usage: python3 build_field.py --cases 158 164 0 [--width 2400 --quality 90]
"""
import argparse, base64, io, json
import numpy as np
from scipy.interpolate import LinearNDInterpolator
from matplotlib.path import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from PIL import Image

GAMMA = 1.4
# colour map for the dark background of the viewer: suction (C_p < 0) blue, C_p = 0 the background colour (the far
# field merges with it), compression orange-red
CMAP = LinearSegmentedColormap.from_list('sharp', ['#bcd3ff', '#5b8cff', '#2a4fae', '#171c25', '#a8441a', '#ff7a1a', '#ffd2a6'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cases', type=int, nargs='+', required=True, help='column of each case in the field file')
    ap.add_argument('--airfoil', default='airfoil.json')
    ap.add_argument('--width', type=int, default=2400, help='image width in pixels')
    ap.add_argument('--quality', type=int, default=90, help='WebP quality')
    ap.add_argument('--out', default='field.json')
    args = ap.parse_args()

    xyz = np.fromfile('field_xyz.bin', '<f8').reshape(-1, 3)
    af = json.load(open(args.airfoil))
    ax_, ay_ = np.array(af['x']), np.array(af['y'])
    le, te = ax_.min(), ax_.max(); c = te - le
    # the field is given on the mid-span plane y = const: in-plane coordinates (x, z), z vertical
    xz = xyz[:, [0, 2]]
    print('field points', len(xz), 'x', xz[:, 0].min(), xz[:, 0].max(), 'z', xz[:, 1].min(), xz[:, 1].max())

    # grid around the airfoil, in airfoil coordinates
    x0, x1 = le - 0.45 * c, te + 0.45 * c
    y0, y1 = -0.5 * c, 0.5 * c
    W = args.width; H = int(round(W * (y1 - y0) / (x1 - x0)))
    gx, gy = np.meshgrid(np.linspace(x0, x1, W), np.linspace(y1, y0, H))
    box = (xz[:, 0] > x0 - 0.1 * c) & (xz[:, 0] < x1 + 0.1 * c) & (xz[:, 1] > y0 - 0.1 * c) & (xz[:, 1] < y1 + 0.1 * c)
    pts = xz[box]
    print('points in the box', len(pts))
    upstream = xz[:, 0] < le - 2.5 * c
    inside = Path(np.c_[ax_, ay_]).contains_points(np.c_[gx.ravel(), gy.ravel()]).reshape(H, W)
    # alpha: transparent inside the airfoil, smooth fade towards the borders of the image
    u = np.linspace(-1, 1, W)[None, :]; v = np.linspace(-1, 1, H)[:, None]
    edge = np.clip((1 - np.maximum(np.abs(u) ** 6 + np.abs(v) ** 6, 0) ** (1 / 6)) / 0.22, 0, 1)
    alpha = edge ** 1.5 * (~inside)

    tri = None
    out = []
    for k, case in zip(args.cases, af['cases']):
        p = np.fromfile(f'field_p_{k}.bin', '<f8')
        pinf = np.median(p[upstream]); M = case['mach']
        cp = (p - pinf) / (0.5 * GAMMA * pinf * M * M)
        if tri is None:
            interp = LinearNDInterpolator(pts, cp[box]); tri = interp.tri
        else:
            interp = LinearNDInterpolator(tri, cp[box])
        g = interp(gx, gy)
        # check against the surface C_p of the database
        surf = LinearNDInterpolator(tri, cp[box])(ax_ * 1.0, ay_ * 1.0)
        ok = ~np.isnan(surf)
        err = np.abs(surf[ok] - np.array(case['cp'])[ok])
        print(f"case {k} ({case['name']}, M={M}, aoa={case['aoa']}): p_inf={pinf:.1f}, |Cp_field - Cp_db| at the wall: "
              f"median {np.median(err):.3f}, 95% {np.percentile(err, 95):.3f}")

        lo = min(-0.05, float(np.percentile(case['cp'], 1))); hi = max(0.05, float(np.percentile(case['cp'], 99)))
        norm = TwoSlopeNorm(vmin=lo, vcenter=0.0, vmax=hi)
        gf = np.where(np.isnan(g), 0.0, g)
        fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
        axp = fig.add_axes([0, 0, 1, 1]); axp.set_axis_off()
        axp.imshow(gf, cmap=CMAP, norm=norm, extent=(x0, x1, y0, y1), interpolation='bilinear')
        axp.set_xlim(x0, x1); axp.set_ylim(y0, y1)
        buf = io.BytesIO(); fig.savefig(buf, format='png', dpi=100); plt.close(fig)
        rgb = np.array(Image.open(buf).convert('RGB').resize((W, H)))
        rgba = np.dstack([rgb, (255 * alpha).astype(np.uint8)])
        wb = io.BytesIO(); Image.fromarray(rgba, 'RGBA').save(wb, 'WEBP', quality=args.quality, method=6)
        stops = ', '.join(f'{matplotlib.colors.to_hex(CMAP(norm(v)))} {100 * (v - lo) / (hi - lo):.1f}%'
                          for v in np.linspace(lo, hi, 11))
        out.append({'image': 'data:image/webp;base64,' + base64.b64encode(wb.getvalue()).decode(),
                    'lo': round(lo, 3), 'hi': round(hi, 3), 'gradient': f'linear-gradient(to right, {stops})'})
        print(f'  image {W}x{H}, {len(wb.getvalue()) // 1024} KB')

    json.dump({'extent': [x0, x1, y0, y1], 'cases': out}, open(args.out, 'w'), separators=(',', ':'))


if __name__ == '__main__':
    main()

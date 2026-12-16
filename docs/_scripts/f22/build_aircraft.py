#!/usr/bin/env python3
"""Low-poly aircraft and wing section for the 3D animation of the Database section of the website.

Input: the surface mesh of the SSAM-Gen5 generic fifth-generation aircraft (Giannelis et al., Aerospace 10:746, 2023)
in pyLOM HDF5 format (ssam.h5: full aircraft, nose at x = 0, span along y, z up).
Outputs (copy them to docs/src/f22/):
    aircraft.bin   decimated surface: uint32 nverts, uint32 ntris, uint32 index size (2 or 4 bytes),
                   float32 xyz[nverts*3], uint16/uint32 triangles[ntris*3] (little endian)
    section.json   wing section at y = Y_CUT (closed loop in the x-z plane, from the full-resolution mesh)

Needs numpy, h5py and vtk.   Usage: python3 build_aircraft.py ssam.h5 [--y 0.10] [--triangles 40000]
"""
import argparse, json, struct
import h5py
import numpy as np
import vtk
from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray, vtk_to_numpy


def polydata(xyz, con):
    pts = vtk.vtkPoints(); pts.SetData(numpy_to_vtk(xyz, deep=True))
    cells = np.hstack([np.full((len(con), 1), 3), con]).astype(np.int64).ravel()
    ca = vtk.vtkCellArray(); ca.SetCells(len(con), numpy_to_vtkIdTypeArray(cells, deep=True))
    pd = vtk.vtkPolyData(); pd.SetPoints(pts); pd.SetPolys(ca)
    return pd


def section_loops(pd, y):
    plane = vtk.vtkPlane(); plane.SetOrigin(0, y, 0); plane.SetNormal(0, 1, 0)
    cut = vtk.vtkCutter(); cut.SetCutFunction(plane); cut.SetInputData(pd)
    strip = vtk.vtkStripper(); strip.SetInputConnection(cut.GetOutputPort()); strip.JoinContiguousSegmentsOn()
    strip.Update()
    out = strip.GetOutput()
    p = vtk_to_numpy(out.GetPoints().GetData())
    loops, lines, ids = [], out.GetLines(), vtk.vtkIdList()
    lines.InitTraversal()
    while lines.GetNextCell(ids):
        loops.append(p[[ids.GetId(i) for i in range(ids.GetNumberOfIds())]])
    return loops


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mesh')
    ap.add_argument('--y', type=float, default=0.10, help='spanwise station of the cut (innermost wing partition)')
    ap.add_argument('--triangles', type=int, default=40000)
    args = ap.parse_args()

    with h5py.File(args.mesh, 'r') as h:
        xyz = h['MESH/xyz'][:]
        con = h['MESH/connectivity'][:]
    full = polydata(xyz, con)

    # wing section at y = Y_CUT: the loop that spans the wing chord (the stabilator and the fins are other loops)
    loops = [l for l in section_loops(full, args.y) if abs(l[:, 2]).max() < 0.02 and l[:, 0].min() < 0.5]
    wing = max(loops, key=lambda l: np.ptp(l[:, 0]))
    step = max(1, len(wing) // 400)
    loop = wing[::step, [0, 2]]
    le, te = wing[:, 0].min(), wing[:, 0].max()
    print(f'section y={args.y}: {len(wing)} points, x=[{le:.4f},{te:.4f}], chord {te-le:.4f}, '
          f't/c {np.ptp(wing[:, 2]) / (te - le):.4f}')

    # decimated surface
    dec = vtk.vtkQuadricDecimation(); dec.SetInputData(full)
    dec.SetTargetReduction(1 - args.triangles / len(con)); dec.VolumePreservationOn(); dec.Update()
    clean = vtk.vtkCleanPolyData(); clean.SetInputConnection(dec.GetOutputPort()); clean.Update()
    out = clean.GetOutput()
    pts = vtk_to_numpy(out.GetPoints().GetData()).astype(np.float32)
    tris = vtk_to_numpy(out.GetPolys().GetConnectivityArray()).reshape(-1, 3)
    isize = 2 if len(pts) < 65536 else 4
    with open('aircraft.bin', 'wb') as f:
        f.write(struct.pack('<III', len(pts), len(tris), isize))
        f.write(pts.astype('<f4').tobytes())
        f.write(tris.astype('<u2' if isize == 2 else '<u4').tobytes())
    print(f'aircraft.bin: {len(pts)} points, {len(tris)} triangles')

    with open('section.json', 'w') as f:
        json.dump({'y': args.y, 'le': round(float(le), 5), 'te': round(float(te), 5),
                   'loop': np.round(loop, 5).tolist()}, f, separators=(',', ':'))


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Airfoil of the challenge and C_p of three representative conditions, for the 3D animation of the website.

Reads the Kaggle CSV files (airfoil_coordinates.csv and train.csv) and writes airfoil.json with the contour
(every STEP-th surface point, in the order of the database, starting and ending at the leading edge) and the
pressure coefficient of the subsonic, transonic and supersonic cases.
Only the Python standard library is needed.   Usage: python3 build_airfoil.py <kaggle data dir> [--step 3]
"""
import argparse, csv, json, pathlib

CASES = [("Subsonic", "146"), ("Transonic", "101"), ("Supersonic", "0")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('data', type=pathlib.Path)
    ap.add_argument('--step', type=int, default=3)
    ap.add_argument('--out', type=pathlib.Path, default=pathlib.Path('airfoil.json'))
    args = ap.parse_args()

    coords = list(csv.DictReader(open(args.data / 'airfoil_coordinates.csv')))
    keep = list(range(0, len(coords), args.step))
    if keep[-1] != len(coords) - 1:
        keep.append(len(coords) - 1)

    wanted = {cid: name for name, cid in CASES}
    cp, cond = {cid: {} for cid in wanted}, {}
    with open(args.data / 'train.csv') as f:
        for r in csv.DictReader(f):
            if r['case_id'] in wanted:
                cp[r['case_id']][int(r['point_id'])] = float(r['cp'])
                cond[r['case_id']] = (float(r['mach']), float(r['aoa']))

    data = {
        'x': [round(float(coords[i]['x']), 6) for i in keep],
        'y': [round(float(coords[i]['y']), 6) for i in keep],
        'cases': [{'name': name, 'mach': round(cond[cid][0], 3), 'aoa': round(cond[cid][1], 2),
                   'cp': [round(cp[cid][i], 4) for i in keep]} for name, cid in CASES],
    }
    args.out.write_text(json.dumps(data, separators=(',', ':')))
    print(f'{args.out}: {len(keep)} points, cases', [(c['name'], c['mach'], c['aoa']) for c in data['cases']])


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Export the MLP baseline of the paper for the interactive demo of the Methods section (docs/src/model/data.js).

The website runs the network in the browser (docs/src/model/demo.js, WebGL2), so this script writes everything it
needs into a plain script (window.MLP_DATA = {...}), as the 3D animation does, so that the page also works when it is
opened as a local file:

    - the weights and biases of one seed, in half precision (base64, little endian; layer by layer, the weight
      matrix (outputs x inputs, row-major) and then the bias). Rounding the weights to float16 changes the predicted
      C_p by 7e-5 (RMS) and leaves the validation RMSE unchanged: less than the difference between the float32 network
      and the predictions of pyLOM, computed on the GPU with TF32 matrix products.
    - the min-max scaler of the inputs (x, z, aoa, mach) and the standard scaler of C_p.
    - the coordinates of the 8,181 surface points (float32, base64), in the order of the database (closed contour
      from the leading edge along the upper surface to the trailing edge and back along the lower surface).
    - the (Mach, aoa) of the training and validation conditions, on which the final models were trained (shown on
      the map of the demo). Never put test conditions or test data on the website.

Usage (needs numpy and torch, to read the checkpoint; the model folder is that of the HPC runs, e.g.
mn5-tifon/models/mlp_vanilla_hpo):

    python3 docs/_scripts/model/export_mlp.py <model dir> --seed 3
    python3 docs/_scripts/model/export_mlp.py --versions-only      # after editing demo.js: only update the ?v= of index.html
"""
import argparse
import base64
import csv
import glob
import hashlib
import json
import re
from pathlib import Path

DOCS = Path(__file__).resolve().parents[2]
OUT = DOCS / "src" / "model" / "data.js"


def update_versions():
    """Version of demo.js and data.js in docs/index.html (content hash), so that browsers never mix a new page with
    cached files of an older version (GitHub Pages lets them cache the files for 10 minutes)."""
    index = DOCS / "index.html"
    html = index.read_text(encoding="utf-8")
    for name in ("demo.js", "data.js"):
        v = hashlib.sha1((OUT.parent / name).read_bytes()).hexdigest()[:8]
        html, n = re.subn(rf'src/model/{re.escape(name)}(\?v=[0-9a-f]+)?"', f'src/model/{name}?v={v}"', html)
        print(f"{name}: v={v} ({n} reference{'s' if n != 1 else ''})")
    index.write_text(html, encoding="utf-8")


def training_conditions(model_dir):
    """Unique (mach, aoa) of the inputs of the training and validation sets (x_train.csv, x_val.csv)."""
    seen = {}
    for name in ("x_train.csv", "x_val.csv"):
        with open(model_dir / "validation" / name, newline="") as f:
            for row in csv.DictReader(f):
                key = (row["mach"], row["aoa"])
                if key not in seen:
                    seen[key] = (float(row["mach"]), float(row["aoa"]))
    return sorted(seen.values())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model_dir", type=Path, nargs="?", help="folder of the model (models/, validation/, airfoil.npy)")
    ap.add_argument("--seed", type=int, default=3, help="seed of the exported network (default 3: the median test RMSE)")
    ap.add_argument("--versions-only", action="store_true", help="only update the versions (?v=) in index.html")
    a = ap.parse_args()
    if a.versions_only:
        update_versions()
        return
    if a.model_dir is None:
        ap.error("the model folder is required")

    import numpy as np
    import torch

    d = a.model_dir
    (ckpt_path,) = glob.glob(str(d / "models" / f"seed_{a.seed}" / "*.pth"))
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    act = getattr(ckpt["activation"], "__name__", str(ckpt["activation"]))
    if act != "elu" or ckpt.get("p_dropouts", 0) not in (0, 0.0):
        raise SystemExit(f"demo.js implements an MLP with ELU activations and no dropout (found {act})")
    sd = ckpt["state_dict"]
    n_hidden = ckpt["n_layers"] + 1                         # pyLOM MLP: n_layers + 1 hidden layers, then oupt
    names = [f"layers.{i}" for i in range(n_hidden)] + ["oupt"]
    layers, blob = [], bytearray()
    for nm in names:
        w = sd[f"{nm}.weight"].double().numpy()
        b = sd[f"{nm}.bias"].double().numpy()
        layers.append(list(w.shape))
        blob += w.astype("<f2").tobytes() + b.astype("<f2").tobytes()
    n_params = sum(o * i + o for o, i in layers)

    inp = json.loads((d / "models" / "inputs_scaler.json").read_text())
    outp = json.loads((d / "models" / "outputs_scaler.json").read_text())
    assert inp["type"] == "minmax" and outp["type"] == "standard"

    mesh = np.load(d / "airfoil.npy").astype("<f4")         # (8181, 2): x, z (m)
    le, te = int(np.argmin(mesh[:, 0])), int(np.argmax(mesh[:, 0]))
    assert le == 0 and np.all(np.diff(mesh[: te + 1, 0]) > 0) and np.all(np.diff(mesh[te:, 0]) < 0), \
        "the points must go from the leading edge along one surface to the trailing edge and back"
    assert mesh[1:te, 1].min() > 0 and mesh[te + 1:, 1].max() < 0, "upper surface first"

    seeds = {}
    with open(d / "validation" / "metrics_per_seed.csv", newline="") as f:
        for r in csv.DictReader(f):
            if r["set"] == "test":
                seeds[int(r["seed"])] = float(r["rmse"])
    summary = json.loads((d / "validation" / "analysis_summary.json").read_text())

    conds = training_conditions(d)
    data = {
        "model": "MLP", "seed": a.seed, "activation": "elu", "layers": layers, "params": n_params,
        "epochs": summary.get("final_training_epochs"), "trainingData": summary.get("final_training_data"),
        "testRmse": seeds.get(a.seed), "testRmseSeeds": [seeds[k] for k in sorted(seeds)],
        "inputs": {"names": ["x", "z", "aoa", "mach"], "range": inp["feature_range"],
                   "min": [p["min"] for p in inp["variable_scaling_params"]],
                   "max": [p["max"] for p in inp["variable_scaling_params"]]},
        "output": {"mean": outp["variable_scaling_params"][0]["mean"], "std": outp["variable_scaling_params"][0]["std"]},
        "trailingEdge": te,
        "points": base64.b64encode(mesh.tobytes()).decode(),
        "weights": base64.b64encode(bytes(blob)).decode(),
        "conditions": [[round(m, 4), round(al, 4)] for m, al in conds],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        "// Generated by docs/_scripts/model/export_mlp.py: MLP baseline of the paper (weights in half precision, scalers,\n"
        f"// surface points and training conditions) for the interactive demo of the Methods section. Do not edit by hand.\n"
        "window.MLP_DATA = " + json.dumps(data, separators=(",", ":")) + ";\n", encoding="utf-8")
    print(f"{OUT}: {OUT.stat().st_size // 1024} KB; seed {a.seed}, {len(layers)} layers, {n_params} parameters, "
          f"{len(conds)} training conditions, test RMSE {data['testRmse']}")
    update_versions()


if __name__ == "__main__":
    main()

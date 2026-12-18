# Maintenance scripts of the website

The website of the challenge is the static page `docs/index.html`, served by GitHub Pages from the `docs/` folder of
`main`. This folder holds the scripts that generate or update parts of it. GitHub Pages does not publish folders whose
name starts with `_`, so these files stay out of the website.

| Script | Purpose |
|---|---|
| `sync_paper_metadata.py` | Copies the title, authors and affiliations of the paper into the website |
| `sync_readme.py` | Copies the citation and the acknowledgements of the website into the README of the repository |
| `update_leaderboard.py` | Downloads the Kaggle leaderboard for the Results section (daily GitHub Action) |
| `database_figures.py` | Figures of the Database section |
| `f22/` | Data of the 3D animation of the Database section |
| `model/export_mlp.py` | Network of the interactive demo of the Methods section |

## Paper metadata

The title, authors and affiliations of the website are copied from the paper. After any change of the paper metadata,
run (only the Python standard library is needed):

```bash
python3 docs/_scripts/sync_paper_metadata.py path/to/paper/main.tex          # update docs/index.html
python3 docs/_scripts/sync_paper_metadata.py path/to/paper/main.tex --check  # only check that it is up to date
```

The script rewrites the blocks between the `<!-- BEGIN paper:... -->` / `<!-- END paper:... -->` markers of
`docs/index.html` and the title and author fields of the BibTeX entry of the paper. Do not edit those blocks by hand.

## README

The website is the single source of the citation (BibTeX) and the acknowledgements. The README of the repository gets
a copy of them in the blocks between the `<!-- BEGIN site:... -->` / `<!-- END site:... -->` markers; do not edit
those blocks by hand. The GitHub Action `.github/workflows/sync-readme.yml` updates them after every push to `main`
that changes `docs/index.html`. To do it by hand:

```bash
python3 docs/_scripts/sync_readme.py           # update README.md
python3 docs/_scripts/sync_readme.py --check   # only check that it is up to date
```

## Kaggle leaderboard

The Results section shows a single leaderboard that joins the public leaderboard of the Kaggle competition, stored in
`docs/src/leaderboard.js`, and the baselines of the paper, in `docs/src/baselines.js` (paper test RMSE, and the name of
the Kaggle team of the baselines already submitted, whose Kaggle score is shown instead).
The GitHub Action `.github/workflows/update-kaggle-leaderboard.yml` updates it every day at 00:00 UTC (or on demand from
the Actions tab, "update-kaggle-leaderboard" → "Run workflow") with `update_leaderboard.py`, and commits it to `main`
only when the leaderboard has changed. It needs the repository secret `KAGGLE_API_TOKEN` (an API token of the Kaggle
settings page; the legacy `KAGGLE_USERNAME` + `KAGGLE_KEY` pair also works). To update it by hand:

```bash
pip install kaggle six
KAGGLE_API_TOKEN=... python3 docs/_scripts/update_leaderboard.py      # download from Kaggle
python3 docs/_scripts/update_leaderboard.py --csv leaderboard.csv     # or use a CSV downloaded from Kaggle
```

## 3D animation of the Database section

`docs/src/f22/viewer.js` (three.js, loaded from jsDelivr) shows the SSAM-Gen5 aircraft (Giannelis et al., 2023), the
cut of its innermost wing partition (y = 0.10 in the units of the model) and the airfoil of the database with the
C<sub>p</sub> field of three training conditions (`f22/build_field.py` explains how to extract them from the field
database with `h5dump`). Its data, `docs/src/f22/data.js`, are generated with the scripts of `f22/`:

```bash
python3 docs/_scripts/f22/build_aircraft.py ssam.h5            # numpy, h5py, vtk: aircraft.bin + section.json
python3 docs/_scripts/f22/build_airfoil.py <kaggle data dir>   # standard library: airfoil.json (3 training conditions)
python3 docs/_scripts/f22/build_field.py --cases 158 164 0     # numpy, scipy, matplotlib, Pillow: field.json
python3 docs/_scripts/f22/pack_data.py <dir with the 4 files>  # also after editing viewer.js (updates ?v= in index.html)
```

Add `?f22t=<seconds>` to the URL of the page to freeze the animation at a given time.

## Figures of the Database section

`database_figures.py` draws the SVG figures of the Database section (`docs/src/images/database/`) from the data of
the figures of the paper (folder `fig/` of the Overleaf project) and the Kaggle CSV files. The C<sub>p</sub> figure uses
only training conditions (the three cases of the 3D animation): never use test conditions on the website.

```bash
python3 docs/_scripts/database_figures.py <paper fig dir> <kaggle data dir>
```

`docs/src/images/database/split.webp` is the split figure of the paper (`fig/dataset_split.png`), resized.

## Interactive demo of the Methods section

"Try the MLP in your browser" (`docs/src/model/demo.js`) predicts the C<sub>p</sub> of the flight condition chosen with
two sliders (Mach number 0.3–1.5, angle of attack 0°–5°) or on a map of the training conditions, with the MLP baseline
of the paper running in the browser: WebGL2 (one render pass per layer, float32), or JavaScript on the CPU if WebGL2 is
not available. Its data, `docs/src/model/data.js` (weights of one seed in float16, scalers, surface points and the
(Mach, α) of the training and validation conditions, about 2 MB), are exported from the results of the HPC runs (the
folder of the model, with `models/`, `validation/` and `airfoil.npy`) with numpy and torch:

```bash
python3 docs/_scripts/model/export_mlp.py <path>/models/mlp_vanilla_hpo --seed 3   # data.js (and the ?v= of index.html)
python3 docs/_scripts/model/export_mlp.py --versions-only                          # after editing demo.js
```

Seed 3 is the median of the five seeds in test RMSE. The caption of the demo takes the seed, the number of parameters,
the test RMSE of the seed and the number of training conditions from `data.js`. Only training and validation conditions
go into the demo: never test data. Add `?mlpcpu` to the URL of the page to force the CPU.

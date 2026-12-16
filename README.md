# sharp-raptor-challenge
Challenge

## Website

The challenge website is the static page in `docs/` (`docs/index.html`, served by GitHub Pages).

The title, authors and affiliations of the website are copied from the paper. After any change of the paper metadata,
run (only the Python standard library is needed):

```bash
python3 scripts/sync_paper_metadata.py path/to/paper/main.tex          # update docs/index.html
python3 scripts/sync_paper_metadata.py path/to/paper/main.tex --check  # only check that it is up to date
```

The script rewrites the blocks between the `<!-- BEGIN paper:... -->` / `<!-- END paper:... -->` markers of
`docs/index.html` and the title and author fields of the BibTeX entry of the paper. Do not edit those blocks by hand.

### Kaggle leaderboard

The Results section shows a single leaderboard that joins the public leaderboard of the Kaggle competition, stored in
`docs/src/leaderboard.js`, and the baselines of the paper, in `docs/src/baselines.js` (paper test RMSE, and the name of
the Kaggle team of the baselines already submitted, whose Kaggle score is shown instead).
The GitHub Action `.github/workflows/update-kaggle-leaderboard.yml` updates it every day at 00:00 UTC (or on demand from the
Actions tab, "update-kaggle-leaderboard" → "Run workflow") with `scripts/update_leaderboard.py`, and commits it to
`main` only when the leaderboard has changed. It needs the repository secret `KAGGLE_API_TOKEN` (an API token of
the Kaggle settings page; the legacy `KAGGLE_USERNAME` + `KAGGLE_KEY` pair also works). To update it by hand:

```bash
pip install kaggle six
KAGGLE_API_TOKEN=... python3 scripts/update_leaderboard.py         # download from Kaggle
python3 scripts/update_leaderboard.py --csv leaderboard.csv        # or use a CSV downloaded from Kaggle
```

### 3D animation of the Database section

`docs/src/f22/viewer.js` (three.js, loaded from jsDelivr) shows the SSAM-Gen5 aircraft (Giannelis et al., 2023),
the cut of its innermost wing partition (y = 0.10 in the units of the model) and the airfoil of the database
with the C<sub>p</sub> field of three training conditions (`build_field.py` explains how to extract them from the field
database with `h5dump`). Its data, `docs/src/f22/data.js`, are generated with the scripts of `scripts/f22/`:

```bash
python3 scripts/f22/build_aircraft.py ssam.h5            # numpy, h5py, vtk: aircraft.bin + section.json
python3 scripts/f22/build_airfoil.py <kaggle data dir>   # standard library: airfoil.json (3 training conditions)
python3 scripts/f22/build_field.py --cases 158 164 0     # numpy, scipy, matplotlib, Pillow: field.json (C_p field)
python3 scripts/f22/pack_data.py <dir with the four files>   # also after editing viewer.js (updates ?v= in index.html)
```

Add `?f22t=<seconds>` to the URL of the page to freeze the animation at a given time.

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

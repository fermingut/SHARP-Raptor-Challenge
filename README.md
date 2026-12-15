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

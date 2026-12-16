#!/usr/bin/env python3
"""Copy the citation (BibTeX) and the acknowledgements of the website into the README.

The website (docs/index.html) is the single source: this script rewrites the blocks of README.md between the
markers <!-- BEGIN site:citation --> / <!-- END site:citation --> and <!-- BEGIN site:acknowledgements --> /
<!-- END site:acknowledgements -->. Do not edit those blocks by hand. The GitHub Action
.github/workflows/sync-readme.yml runs it after every push to main that changes docs/index.html.

Only the Python standard library is needed.
    python3 docs/_scripts/sync_readme.py            # update README.md
    python3 docs/_scripts/sync_readme.py --check    # only report whether it is up to date (exit code 1 if not)
"""
import argparse
import html
import re
import sys
from pathlib import Path

DOCS = Path(__file__).resolve().parent.parent
ROOT = DOCS.parent


def pre(page, ident):
    m = re.search(rf'<pre id="{ident}">(.*?)</pre>', page, re.S)
    if not m:
        sys.exit(f"<pre id=\"{ident}\"> not found in docs/index.html")
    return html.unescape(m.group(1)).strip()


def text(fragment):
    """Plain text of an HTML fragment (tags removed, entities decoded, white space collapsed)."""
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", fragment))).strip()


def image(tag, size):
    src = re.search(r'src="([^"]+)"', tag).group(1)
    alt = re.search(r'alt="([^"]*)"', tag)
    return f'<img src="docs/{src}" alt="{alt.group(1) if alt else ""}" {size}>'


def citation(page):
    return ("If you use the SHARP-Raptor Database or this challenge, please cite:\n\n"
            f"```bibtex\n{pre(page, 'bibtex-content')}\n```\n\n"
            "If you use pyLOM, please also cite:\n\n"
            f"```bibtex\n{pre(page, 'bibtex-content-pylom')}\n```")


def acknowledgements(page):
    m = re.search(r'<section id="acknowledgements"[^>]*>(.*?)</section>', page, re.S)
    if not m:
        sys.exit('<section id="acknowledgements"> not found in docs/index.html')
    out = []
    # paragraphs and logo rows, in the order of the page
    for item in re.finditer(r'<p[^>]*>(.*?)</p>|<div class="(funding-logo|partner-grid)[^"]*">(.*?)</div>', m.group(1), re.S):
        if item.group(1) is not None:
            out.append(text(item.group(1)))
            continue
        size = 'width="560"' if item.group(2) == "funding-logo" else 'height="48"'
        logos = []
        for a in re.finditer(r'(?:<a href="([^"]+)"[^>]*>\s*)?(<img [^>]+>)', item.group(3)):
            img = image(a.group(2), size)
            logos.append(f'<a href="{a.group(1)}">{img}</a>' if a.group(1) else img)
        out.append('<p align="center">\n  ' + "\n  ".join(logos) + "\n</p>")
    return "\n\n".join(out)


def replace(readme, name, body):
    pattern = re.compile(rf"(<!-- BEGIN site:{name} -->).*?(<!-- END site:{name} -->)", re.S)
    if not pattern.search(readme):
        sys.exit(f"markers of site:{name} not found in README.md")
    return pattern.sub(lambda m: m.group(1) + "\n" + body + "\n" + m.group(2), readme)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="only check whether README.md is up to date")
    args = ap.parse_args()
    page = (DOCS / "index.html").read_text(encoding="utf-8")
    path = ROOT / "README.md"
    old = path.read_text(encoding="utf-8")
    new = replace(replace(old, "citation", citation(page)), "acknowledgements", acknowledgements(page))
    if new == old:
        print("README.md is up to date")
        return
    if args.check:
        print("README.md is out of date: run python3 docs/_scripts/sync_readme.py")
        sys.exit(1)
    path.write_text(new, encoding="utf-8")
    print("README.md updated")


if __name__ == "__main__":
    main()

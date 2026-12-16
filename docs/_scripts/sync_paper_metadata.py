#!/usr/bin/env python3
"""Copy the title, authors and affiliations of the paper into the website.

The website (docs/index.html) must show the same title, authors and affiliations as the paper. This script reads them
from the LaTeX source of the paper (\\title, \\author[...]{...} and \\affil[...]{...}) and rewrites:

- the <title> of the page and the title/subtitle of the header (blocks between <!-- BEGIN paper:... --> and
  <!-- END paper:... --> markers; the header title is split at the first colon),
- the authors and affiliations of the header,
- the title and author fields of the BibTeX entry of the paper.

Usage:
    python3 docs/_scripts/sync_paper_metadata.py path/to/main.tex            # update docs/index.html
    python3 docs/_scripts/sync_paper_metadata.py path/to/main.tex --check    # only report whether it is up to date

Only the Python standard library is needed. Commented-out lines of the LaTeX source are ignored.
"""
import argparse
import html
import re
import sys
import unicodedata
from pathlib import Path

DEFAULT_HTML = Path(__file__).resolve().parent.parent / "index.html"
BIBTEX_KEY = "sharpraptor2026"

# LaTeX accent commands -> combining characters
ACCENTS = {"'": "\u0301", "`": "\u0300", "^": "\u0302", '"': "\u0308", "~": "\u0303", "c": "\u0327", "v": "\u030c"}
# Unicode characters -> BibTeX escapes
BIBTEX_ESCAPES = {"á": "{\\'a}", "é": "{\\'e}", "í": "{\\'\\i}", "ó": "{\\'o}", "ú": "{\\'u}", "Á": "{\\'A}",
                  "É": "{\\'E}", "Í": "{\\'I}", "Ó": "{\\'O}", "Ú": "{\\'U}", "ñ": "{\\~n}", "Ñ": "{\\~N}",
                  "ü": '{\\"u}', "Ü": '{\\"U}', "ç": "{\\c{c}}", "à": "{\\`a}", "è": "{\\`e}", "ò": "{\\`o}"}


def strip_comments(tex):
    """Removes LaTeX comments (an unescaped % up to the end of the line)."""
    return "\n".join(re.sub(r"(?<!\\)%.*", "", line) for line in tex.splitlines())


def braced(tex, start):
    """Returns the content of the brace group that opens at tex[start] and the index after it."""
    assert tex[start] == "{"
    depth = 0
    for i in range(start, len(tex)):
        if tex[i] == "{":
            depth += 1
        elif tex[i] == "}":
            depth -= 1
            if depth == 0:
                return tex[start + 1:i], i + 1
    raise ValueError("unbalanced braces in the LaTeX source")


def commands(tex, name):
    """Yields (optional argument, mandatory argument) of every \\name[opt]{arg} in the source."""
    for match in re.finditer(r"\\%s\s*(?:\[([^\]]*)\])?\s*{" % name, tex):
        content, _ = braced(tex, match.end() - 1)
        yield (match.group(1) or "").strip(), content


def latex_to_text(text):
    """Converts the LaTeX found in titles, names and affiliations to plain Unicode text."""
    # symbol accents (\'e, \'{e}, {\'\i}) and letter accents only with braces (\c{c}, \v{s})
    text = re.sub(r"\\(['`^\"~])\s*{?\\?([A-Za-z])}?", lambda m: m.group(2) + ACCENTS[m.group(1)], text)
    text = re.sub(r"\\([cv]){\\?([A-Za-z])}", lambda m: m.group(2) + ACCENTS[m.group(1)], text)
    text = text.replace("\\&", "&").replace("---", "\u2014").replace("--", "\u2013").replace("~", " ")
    text = re.sub(r"\\(?:textbf|textit|emph|mbox|text)\s*{([^{}]*)}", r"\1", text)
    text = re.sub(r"\\[A-Za-z]+\s*", "", text).replace("{", "").replace("}", "")
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip()


def read_paper(tex_path):
    tex = strip_comments(Path(tex_path).read_text(encoding="utf-8"))
    titles = [latex_to_text(t) for _, t in commands(tex, "title")]
    if len(titles) != 1:
        sys.exit(f"Expected one \\title in {tex_path}, found {len(titles)}")
    authors = [([a.strip() for a in opt.split(",") if a.strip()], latex_to_text(name))
               for opt, name in commands(tex, "author")]
    affiliations = {opt: latex_to_text(text) for opt, text in commands(tex, "affil")}
    if not authors or not affiliations:
        sys.exit(f"No \\author or \\affil found in {tex_path}")
    missing = {a for marks, _ in authors for a in marks} - set(affiliations)
    if missing:
        sys.exit(f"Affiliations {sorted(missing)} are used by some \\author but not defined with \\affil")
    return titles[0], authors, affiliations


def hyphens(text):
    """Non-breaking hyphens, as in the hand-written header (SHARP-Raptor stays on one line)."""
    return text.replace("-", "&#8209;")


def replace_block(page, name, content, indent):
    pattern = re.compile(r"(<!-- BEGIN paper:%s -->\n)(.*?)(\n[ \t]*<!-- END paper:%s -->)" % (name, name), re.S)
    if not pattern.search(page):
        sys.exit(f"Markers <!-- BEGIN/END paper:{name} --> not found in the HTML file")
    body = "\n".join(indent + line if line else line for line in content.splitlines())
    return pattern.sub(lambda m: m.group(1) + body + m.group(3), page, count=1)


def bibtex_name(name):
    """'First Last' -> 'Last, First' with BibTeX escapes (the last word is taken as the surname)."""
    first, _, last = name.rpartition(" ")
    name = f"{last}, {first}" if first else last
    return "".join(BIBTEX_ESCAPES.get(c, c) for c in name)


def update(page, title, authors, affiliations):
    main, _, subtitle = title.partition(":")
    page = replace_block(page, "head-title", f"<title>{html.escape(title)}</title>", "  ")
    header = f"<h1>{hyphens(html.escape(main.strip()))}</h1>"
    if subtitle.strip():
        header += f'\n<p class="subtitle">{html.escape(subtitle.strip())}</p>'
    page = replace_block(page, "title", header, "      ")

    # Affiliations are numbered as in the paper and listed in that order
    used = sorted({a for marks, _ in authors for a in marks}, key=lambda a: (len(a), a))
    names = ",\n".join(f"  {html.escape(name)}<sup>{','.join(marks)}</sup>" for marks, name in authors)
    affils = "\n".join(f"  <p><sup>{a}</sup> {html.escape(affiliations[a])}</p>" for a in used)
    page = replace_block(page, "authors",
                         f'<p class="authors">\n{names}\n</p>\n\n<div class="affiliations">\n{affils}\n</div>', "      ")

    entry = re.search(r"@\w+{%s,.*?\n\s*}" % BIBTEX_KEY, page, re.S)
    if not entry:
        sys.exit(f"BibTeX entry {BIBTEX_KEY} not found in the HTML file")
    bib_title = "".join(BIBTEX_ESCAPES.get(c, c) for c in title)
    bib_authors = " and ".join(bibtex_name(name) for _, name in authors)
    new_entry = re.sub(r"title={.*?},", lambda m: f"title={{{bib_title}}},", entry.group(0), count=1)
    new_entry = re.sub(r"author={.*?},", lambda m: f"author={{{bib_authors}}},", new_entry, count=1)
    return page.replace(entry.group(0), new_entry)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("tex", help="LaTeX source of the paper (main.tex)")
    parser.add_argument("--html", default=DEFAULT_HTML, type=Path, help=f"website page (default: {DEFAULT_HTML})")
    parser.add_argument("--check", action="store_true", help="do not write; exit with 1 if the page is out of date")
    args = parser.parse_args()

    title, authors, affiliations = read_paper(args.tex)
    page = args.html.read_text(encoding="utf-8")
    new_page = update(page, title, authors, affiliations)
    print("Title:", title)
    for marks, name in authors:
        print(f"  {name} [{','.join(marks)}]")
    if new_page == page:
        print("The website is already up to date with the paper.")
        return
    if args.check:
        print("The website is OUT OF DATE with the paper.")
        sys.exit(1)
    args.html.write_text(new_page, encoding="utf-8")
    print(f"Updated {args.html}")


if __name__ == "__main__":
    main()

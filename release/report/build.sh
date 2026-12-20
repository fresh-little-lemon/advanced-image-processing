#!/bin/sh
set -eu
cd "$(dirname "$0")"
command -v xelatex >/dev/null || { printf '%s\n' 'XeLaTeX is required.' >&2; exit 1; }
command -v bibtex >/dev/null || { printf '%s\n' 'BibTeX is required.' >&2; exit 1; }
xelatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
xelatex -interaction=nonstopmode -halt-on-error main.tex
xelatex -interaction=nonstopmode -halt-on-error main.tex

#!/bin/sh
set -eu
cd "$(dirname "$0")"
if [ -d ../cvpr-draft/.cache ]; then
  export XDG_CACHE_HOME="$(realpath ../cvpr-draft/.cache)"
  set -- -C "$@"
fi
# Fallback for the offline bundle when the system TeX font files are installed.
for font in /usr/share/texlive/texmf-dist/fonts/type1/public/amsfonts/cm/*.pfb; do
  [ -f "$font" ] && [ ! -e "${font##*/}" ] && ln -s "$font" "${font##*/}" || true
done
tectonic -X compile "$@" --keep-logs main.tex

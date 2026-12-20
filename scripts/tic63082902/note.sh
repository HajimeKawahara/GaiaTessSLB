#!/usr/bin/env bash
# Portable from the repository root. All auxiliary TeX products stay in a temporary directory.
set -eu
root=results/followup/tic63082902
dest="$root/${1:-report}"
code=scripts/tic63082902
export SOURCE_DATE_EPOCH=1797724800 FORCE_SOURCE_DATE=1 TZ=UTC
export TEXMFVAR="${TMPDIR:-/tmp}/texmf-tic63082902"
mkdir -p "$TEXMFVAR" "$dest"
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg MPLCONFIGDIR="$TEXMFVAR/mpl" OPENBLAS_NUM_THREADS=1
"${FIT_PY:-$PWD/.venv-nuts/bin/python}" "$code/report_plot.py" "${1:-report}"
aux=$(mktemp -d "${TMPDIR:-/tmp}/tic63082902-note.XXXXXXXX")
for src in figures note; do
  job=tic63082902
  if [ "$src" = figures ]; then job=tic63082902_figures_1-3; fi
  if [ "$src" = note ] && [ "${2:-all}" = figures ]; then break; fi
  for pass in 1 2; do
    uplatex -kanji=utf8 -shell-restricted -halt-on-error -interaction=nonstopmode -output-directory="$aux" -jobname="$job" "\def\workpath{$dest}\input{$code/$src.tex}" > "$aux/$job.console" || { tail -36 "$aux/$job.console"; exit 1; }
  done
  grep -E 'Overfull|Missing character|Warning' "$aux/$job.log" | head -28 || true
  dvipdfmx -q -f uptex-haranoaji.map -f otf-up-haranoaji.map -o "$dest/$job.pdf" "$aux/$job.dvi"
  pdfinfo "$dest/$job.pdf" | grep -E '^Pages|^File size'
done
echo "TeX log directory $aux"

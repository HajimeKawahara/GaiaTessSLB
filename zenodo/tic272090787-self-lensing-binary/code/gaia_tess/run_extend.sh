#!/bin/bash
# Complete the top-600 search (files > 1 MB were skipped on 15 Nov) and extend to the top 2000 ranked targets.
cd /PROJECT_ROOT/discovery/gaia_tess
PY=/PROJECT_ROOT/.venv/bin/python
export GT_NCONN=4 GT_RATE_KBPS=350 GT_MAX_FILE_MB=3
echo "== s05 600 $(date)";  GT_BUDGET_MB=1900 $PY -u s05_download.py 600  > logs/x_s05_600.log 2>&1
echo "== s04 2000 $(date)"; $PY -u s04_tic.py 2000 > logs/x_s04_2000.log 2>&1
echo "== s05 2000 dry $(date)"; GT_BUDGET_MB=9000 $PY -u s05_download.py 2000 --dry > logs/x_s05_2000_dry.log 2>&1
echo "== s05 2000 $(date)"; GT_BUDGET_MB=2600 $PY -u s05_download.py 2000 > logs/x_s05_2000.log 2>&1
echo "== s06 $(date)"; $PY -u s06_search.py 2000 6 > logs/x_s06_2000.log 2>&1
echo "== s07 $(date)"; $PY -u s07_vet.py 5.5 > logs/x_s07_2000.log 2>&1
echo "== s10 $(date)"; $PY -u s10_audit.py 2000 6 > logs/x_s10_2000.log 2>&1
echo "== s12 $(date)"; $PY -u s12_stack.py 2000 6 > logs/x_s12_2000.log 2>&1
echo "== done $(date)"

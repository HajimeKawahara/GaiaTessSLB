#!/bin/bash
# Second pass: sectors 74-79 exist only as v02 files; the first pass recorded them as missing.
cd /PROJECT_ROOT/discovery/gaia_tess
PY=/PROJECT_ROOT/.venv/bin/python
while pgrep -f "run_extend.sh" > /dev/null; do sleep 20; done
echo "== removing false 404 markers $(date)"; find lc -name "qlp_s007[4-9]_*.404" -delete
export GT_NCONN=4 GT_RATE_KBPS=350 GT_MAX_FILE_MB=3
echo "== s05 2000 $(date)"; GT_BUDGET_MB=2500 $PY -u s05_download.py 2000 > logs/y_s05_2000.log 2>&1
echo "== s06 $(date)"; $PY -u s06_search.py 2000 6 > logs/y_s06_2000.log 2>&1
echo "== s07 $(date)"; $PY -u s07_vet.py 5.5 > logs/y_s07_2000.log 2>&1
echo "== s10 $(date)"; $PY -u s10_audit.py 2000 6 > logs/y_s10_2000.log 2>&1
echo "== s12 $(date)"; $PY -u s12_stack.py 2000 6 > logs/y_s12_2000.log 2>&1
echo "== done $(date)"

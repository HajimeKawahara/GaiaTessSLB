"""Rank the expanded catalogue in resumable, bounded CPU batches."""
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

root=Path(__file__).resolve().parents[2]
out=root/'results/compact_extension_20261207'
with (out/'gaia_parameters.csv').open() as f:
    total=len({(r['source_id'],r['solution_type']) for r in csv.DictReader(f)})
digest=hashlib.sha256((root/'-m', 'scripts.search.expand_compact').read_bytes()).hexdigest()
for start in range(0,total,5000):
    stop=min(start+5000,total)
    path=out/'ranking_parts'/f'{start:06d}_{stop:06d}.json'
    if path.exists() and json.loads(path.read_text()).get('code_sha256')==digest:
        continue
    env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1',
         'GAIA_RANK_START':str(start),'GAIA_RANK_STOP':str(stop)}
    for attempt in range(3):
        result=subprocess.run([sys.executable,'-u','-m', 'scripts.search.expand_compact','rank'],env=env)
        if result.returncode==0:break
    if result.returncode:
        sys.exit(result.returncode)
subprocess.run([sys.executable,'-u','-m', 'scripts.search.expand_compact','assemble'],check=True)

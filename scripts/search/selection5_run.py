"""Run unchanged search stages in a separate Selection 5 process and directory."""
import argparse
import json
import os
import runpy
import sys
from scripts.search.selection5_fetch import BATCH, OUT
from scripts.search import selection4_parent as paths

os.environ['GAIA_TESS_BATCH']=BATCH
paths.BATCH,paths.OUT,paths.SAMPLES=BATCH,OUT,paths.ROOT/'data'/BATCH
from scripts.search import search_compact as survey

assert survey.OUT==OUT and OUT.name==BATCH
get_cutout=survey.get_cutout


def cutout(star, sector):
    try:
        return get_cutout(star,sector)
    except ValueError as e:
        if str(e)=='TESScut response is not a ZIP archive':
            path=survey.RAW/'tesscut'/f"tic{star['tic_id']}_s{sector:04d}.zip"
            try:
                response=json.loads(path.read_bytes())
            except ValueError:
                response={}
            if response==dict(results=[],msg='No FFIs found for input target. Cutout not performed.'):
                raise ValueError('TESScut unavailable for this target and sector: '+response['msg']) from e
        raise


survey.get_cutout=cutout


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices='search screen checks supplement grid coherence frames controls aperture'.split())
    args,rest=p.parse_known_args()
    sys.argv=[sys.argv[0]]+rest
    runpy.run_module('scripts.search.selection4_'+args.stage,run_name='__main__',alter_sys=True)


if __name__=='__main__':
    main()

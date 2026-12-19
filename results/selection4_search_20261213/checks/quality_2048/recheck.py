from pathlib import Path
import json,csv
from collections import Counter
import numpy as np


def rd(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def j(path):
    return json.loads(path.read_text())


from scripts.search.selection4_parent import ROOT,OUT
from scripts.search.selection3_review import write_table
from scripts.pixels import pixel_vet
from astropy.io import fits
from scripts.common.pulse_search import template
pixel_vet.PIX = OUT/'checks/quality_2048'
pixel_vet.PIX.mkdir(exist_ok=True)
notes=[]
for r in rd(OUT/'checks/priority_checks.csv')+rd(OUT/'checks/supplement.csv'):
 if not r.get('pixel_error'):continue
 key=r['event_id']
 event=next(e for e in j(OUT/'screen/targets'/(r['source_id']+'.json'))['singles'] if e['event_id']==key)
 result=pixel_vet.inspect(dict(event,pixel_allowed_quality_bits=2048))
 with fits.open(ROOT/result['cutout_path']) as hdul:
  d=hdul[1].data
  inside=template(d['TIME'].astype(float),result['center_btjd'],result['duration_days'])>0
  counts=Counter(map(int,d['QUALITY'][inside]))
 assert sum(counts.values())==counts[2048] and counts[2048]>0
 notes.append(dict(event_id=key,tic_id=r['tic_id'],sector=r['sector'],original_error=r['pixel_error'],shape_pass=r['shape_pass'],
                   local_ppm=r['local_ppm'],quality_zero=counts[0],quality_2048=counts[2048],offset_px=result['difference_offset_pixels'],
                   aperture_ppm=result['independent_aperture_amplitude_ppm'],aperture_fraction=result['positive_difference_in_target_aperture']))
 print(notes[-1])
write_table(pixel_vet.PIX/'summary.csv',notes)

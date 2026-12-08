"""Fetch images for every coverage-selected TIC 382044802 pulse and its Gaia field."""
import os
os.environ['GAIA_TESS_BATCH'] = 'compact_pilot_20261207'
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import json
from scripts.common.archive import ROOT, tap
from scripts.pixels.pixel_vet import inspect, plot
from scripts.common.pulse_search import write_csv

BASE = ROOT/'results/compact_pilot_20261207/tic382044802'
OUT = BASE/'prf_centroids'


def main():
    OUT.mkdir(exist_ok=True)
    events = list(csv.DictReader((BASE/'all_predicted_pulses.csv').open()))
    results, failures = [], []
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = {pool.submit(inspect, event): event for event in events}
        for future in as_completed(jobs):
            e = jobs[future]
            try:
                r = future.result()
                r['cutout_sha256'] = hashlib.sha256((ROOT/r['cutout_path']).read_bytes()).hexdigest()
                results.append(r)
                print('IMAGE',e['sector'],e['center_btjd'],'OK',flush=True)
            except Exception as exc:
                failures.append(dict(event_id=e['event_id'],sector=e['sector'],error=str(exc)))
                print('IMAGE ERROR',failures[-1],flush=True)
    for r in results:
        plot(r)
    report = dict(selection='All 38 epochs selected by photometric coverage; no pulse-amplitude or centroid cut.',
                  attempted=len(events),retrieved=len(results),events=sorted(results,key=lambda r:r['center_btjd']),failures=failures)
    (OUT/'image_retrieval.json').write_text(json.dumps(report,indent=2)+'\n')
    write_csv(OUT/'input_events.csv',results)
    query = '''SELECT source_id,ra,dec,ref_epoch,pmra,pmdec,phot_g_mean_mag,phot_bp_mean_mag,phot_rp_mean_mag,
DISTANCE(POINT('ICRS',ra,dec),POINT('ICRS',79.35052259248339,-56.55281937425922)) AS separation_deg
FROM gaiadr4.gaia_source
WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',79.35052259248339,-56.55281937425922,0.05))
AND phot_g_mean_mag<20.5 ORDER BY separation_deg'''
    try:
        neighbors = tap('candidate_382044802_pixel_neighbors',query,10000)
        path=ROOT/'data/raw/candidate_382044802_pixel_neighbors.csv'
        record=dict(complete=True,rows=len(neighbors),path=str(path.relative_to(ROOT)),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),selection='Gaia DR4, radius 180 arcsec, G < 20.5.')
        (OUT/'neighbor_retrieval.json').write_text(json.dumps(record,indent=2)+'\n')
        print('NEIGHBORS',len(neighbors),flush=True)
    except Exception as exc:
        (OUT/'neighbor_retrieval.json').write_text(json.dumps(dict(error=str(exc)),indent=2)+'\n')
        print('NEIGHBOR ERROR',str(exc),flush=True)
    print('COMPLETE',len(results),'failures',len(failures),flush=True)


if __name__ == '__main__':
    main()

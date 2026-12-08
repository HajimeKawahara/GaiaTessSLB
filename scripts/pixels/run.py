"""Rerun SLB5 or SLB6 PRF fits in a fresh directory; retrieve missing images."""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('target', choices=['slb5', 'slb6'])
    parser.add_argument('--outdir', type=Path, required=True)
    args = parser.parse_args()
    out = args.outdir.resolve()
    if not out.is_relative_to(ROOT / 'results/runs') or out == ROOT / 'results/runs':
        parser.error('--outdir must be a new directory beneath results/runs/')
    if out.exists():
        parser.error('Output already exists; choose a new --outdir')
    out.mkdir(parents=True)
    os.environ['GAIA_TESS_BATCH'] = 'compact_pilot_20261207' if args.target == 'slb6' else 'full_sample'
    from scripts.pixels import pixel_vet
    pixel_vet.PIX = out / 'images'
    pixel_vet.PIX.mkdir()
    if args.target == 'slb6':
        from scripts.pixels import prepare_382044802_pixels as prepare
        from scripts.pixels import inspect_382044802_pixels as sectors
        from scripts.pixels import inspect_382044802_event_centroids as events
        prepare.OUT = sectors.OUT = events.SECTOR_OUT = out / 'sectors'
        events.OUT = out / 'events'
        sys.argv = [prepare.__file__]
        prepare.main()
        retrieval = json.loads((prepare.OUT / 'image_retrieval.json').read_text())
        if retrieval['failures']:
            raise RuntimeError('Image retrieval incomplete; inspect image_retrieval.json')
        sectors.main()
        report = json.loads((sectors.OUT / 'run_summary.json').read_text())
        if report['failures']:
            raise RuntimeError('Sector fits incomplete; inspect run_summary.json')
        # Sequential execution keeps explicit output paths on all platforms.
        events.OUT.mkdir()
        rows = [r for sector in sorted({e['sector'] for e in retrieval['events']})
                for r in events.run_sector(sector)]
        events.summarize(rows)
    else:
        from scripts.pixels import inspect_prf_centroids as prf
        from scripts.pixels import finish_centroid_checks as finish
        selected = prf.events()
        prf.OUT = finish.OUT = out / 'events'
        prf.OUT.mkdir()
        (prf.OUT / 'optimizer_checks').mkdir()
        rows = []
        for event in selected:
            # Use the retained event selection, but accept a newly retrieved FITS name.
            if not (ROOT / event['path']).exists():
                image = pixel_vet.inspect(dict(source_id='5213080743808714112',
                    tic_id='272090787', sector=event['sector'], center_btjd=event['center'],
                    duration_days=float(prf.DURATION), event_id=f"{event['kind']}_s{event['sector']:04d}"))
                event = {**event, 'path':image['cutout_path']}
            rows.append(finish.polish(prf.run_event(event)))
        if len(rows) != 17 or any(not r['fit_success'] or any(not m['success'] for m in r['mocks']) for r in rows):
            raise RuntimeError('Incomplete PRF fits; inspect the per-event records')
        prf.summarize(rows)
        field = json.loads((prf.BASE / 'prf_centroids/field_stars.json').read_text())
        finish.figures(rows, field)
    (out / 'run_request.json').write_text(json.dumps(dict(target=args.target,
        mode='Fresh PRF/injection calculation; retrieved images may differ from historical bytes.',
        original_products_preserved=True), indent=2) + '\n')


if __name__ == '__main__':
    main()

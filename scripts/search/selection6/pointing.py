"""Map conditional pulse ephemerides onto proposed TESS sectors 112 to 134.

The day boundaries from HEASARC are rounded and the pointings are plans.
A star in the field can still be unobserved, e.g. during a downlink. These
calculations assume the selected clock is real and do not identify a lens.
"""
import argparse
from datetime import datetime,timedelta,timezone
import re
from importlib.metadata import version
import numpy as np
import tess_stars2px as fov
from astropy.coordinates import SkyCoord

from . import OUT, ROOT, CAT, sha, load, dump
from .roster import records
from .reselect import pin
from .long_timing import geocentric
from .catalog import write

PLACE = OUT/'pointing'
SOURCE = 'https://heasarc.gsfc.nasa.gov/docs/tess/sector.html'
SHORT,LONG = '1419782601691058304','1421967331295575424'


def program(model):
    content = (PLACE/'sector.html').read_text()
    planning = {}
    for k in range(112,135):
        section = content.split('>s'+str(k)+'</a>')[1].split('</tr>')[0]
        entries = re.findall(r'<td>([^<]+)</td>',section)
        sky = [float(z) for z in entries[1].split(',')]+[float(entries[2])]
        times = [datetime.strptime(re.sub('&nbsp;?', ' ',v).strip(),'%Y %b %d').date().isoformat()
                 for v in entries[3:5]]
        i, = np.flatnonzero(model.sectors==k)
        position = [float(a[i]) for a in (model.ras,model.decs,model.rolls)]
        assert np.max(np.abs(np.array(sky)-position))<=.0051
        if planning:
            assert planning[k-1]['stop']==times[0]
        planning[k] = dict(sector=k,start=times[0],stop=times[1],ra_dec_roll=position)
    return planning


def projections(t):
    tic = int(t['tic_id'])
    ra,dec = float(t['ra']),float(t['dec'])
    hits,model = {},None
    for flag in (False,True):
        key,_,_,sector,cam,det,col,row,model = fov.tess_stars2px_function_entry(tic,ra,dec,aberrate=flag)
        assert set(key)=={tic}
        for s,c,d,x,y in zip(sector,cam,det,col,row,strict=True):
            hits[int(s),flag] = (int(c),int(d),float(x),float(y))
    return model,hits


def times():
    # Keep the selected long-period extrapolation and its local alternative.
    for r in records(CAT/'long_extrapolation.csv'):
        if r['source_id']!=LONG or r['pc']!='4' or r['hypothesis']!='central':
            continue
        for label in ['nominal','local']:
            time = float(r[label+'_btjd'])
            yield dict(source_id=LONG,cycle=int(r['cycle']),clock=label,btjd=time,
                        local_abs90_days=float(r['absolute_90_days']) if label=='local' else None,
                        width_days=float(r['width_days'])),r[label+'_utc_geocenter']
    k = SHORT+'_periodic'
    g = load(OUT/'gaia_checks'/(k+'.json'))['valid']['fits']['free']
    b = load(OUT/'prf'/k/'result.json')
    shared = load(OUT/'clock_scan'/SHORT/'results.json')['shared']['positive']
    cov = np.array(g['epoch_period_covariance'])
    original = {int(r['cycle']):r for r in records(CAT/'timing_2027.csv')}
    event, = [r for r in records(CAT/'repeated.csv') if r['event_id']==k]
    for n in range(60,76):
        center = g['t0_btjd']+n*g['theta'][0]
        v = np.array([n,1.])
        for label,x in [('gaia',None),('bls',b),('shared',shared)]:
            time = center if x is None else x['center']+x['period']*round((center-x['center'])/x['period'])
            if n in original:
                assert abs(float(original[n][label+'_btjd'])-time)<1.e-7
            yield dict(source_id=SHORT,cycle=n,clock=label,btjd=time,
                        gaia_local_sigma_days=float(np.sqrt(v@cov@v)) if x is None else None,
                        width_days=float(event['fit_duration_days'])),None


def run(smoke):
    key = SHORT+'_periodic'
    files = [PLACE/'sector.html',ROOT/'scripts/search/selection6/pointing.py',
             PLACE/'reader/tess_stars2px.py',OUT/'gaia_checks'/(key+'.json'),
             OUT/'prf'/key/'result.json',OUT/'clock_scan'/SHORT/'results.json',
             CAT/'long_extrapolation.csv',CAT/'timing_2027.csv',CAT/'repeated.csv']
    stars,checks = {},{}
    for sid in (LONG,SHORT):
        f = OUT/'targets'/(sid+'.json')
        files.append(f)
        t = load(f)['match']
        assert sid==t['source_id']
        model,hits = projections(t)
        layout = program(model)
        star = SkyCoord(float(t['ra']),float(t['dec']),unit='deg')
        stars[sid] = t,star,hits
        # Compare the detector numbers against the actual survey in earlier sectors.
        past = load(OUT/'ledger/targets'/(sid+'.json'))
        files.append(OUT/'ledger/targets'/(sid+'.json'))
        past_seen = [q for q in past['sectors'] if q['usable']]
        matches = sum(hits.get((int(q['sector']),False),())[:2]==(int(q['camera']),int(q['ccd']))
                      for q in past_seen)
        assert matches==len(past_seen)
        checks[sid] = dict(past=len(past_seen),predicted=matches)
    rows = []
    for entry,expected in times():
        t,coord,hits = stars[entry['source_id']]
        utc,_ = geocentric(entry['btjd'],coord)
        assert expected is None or expected==utc
        dt = datetime.fromisoformat(utc).replace(tzinfo=timezone.utc)
        date = utc[:10]
        selected = [s for s,p in layout.items() if p['start']<=date<p['stop']]
        if not selected:
            assert date>=layout[134]['stop']
            continue
        s, = selected
        base = layout[s]
        edge = min(abs((dt.replace(tzinfo=None)-datetime.fromisoformat(base[name])).total_seconds())/86400.
                   for name in ['start','stop'])
        pred = hits.get((s,False),(None,)*4)
        aber = hits.get((s,True),(None,)*4)
        row = dict(tic_id=t['tic_id'],**entry,utc_geocenter=utc,
                   jst_geocenter=dt.astimezone(timezone(timedelta(hours=9))).isoformat(),
                   ra_deg=t['ra'],dec_deg=t['dec'],sector=s,sector_start=base['start'],sector_stop=base['stop'],
                   days_to_boundary=edge,within_two_days=edge<2,planned_detector=bool(pred[0]),
                   camera=pred[0],ccd=pred[1],column=pred[2],row=pred[3],
                   aberrated_detector=bool(aber[0]),aberrated_camera=aber[0],aberrated_ccd=aber[1],
                   aberrated_column=aber[2],aberrated_row=aber[3])
        rows.append(row)
    rows.sort(key=lambda r:r['btjd'])
    for r in rows:
        if r['source_id']==LONG or r['planned_detector']:
            print(r['tic_id'],r['cycle'],r['clock'],r['utc_geocenter'],r['sector'],r['camera'],r['ccd'])
    dest = OUT/'smoke/pointing' if smoke else PLACE
    dest.mkdir(parents=True,exist_ok=True)
    path = (dest if smoke else CAT)/'planned_sectors.csv'
    write(path,rows)
    count = sum(r['planned_detector'] for r in rows)
    exact = sum((r['camera'],r['ccd'])==(r['aberrated_camera'],r['aberrated_ccd']) for r in rows)
    print(len(rows),count,exact,checks)
    dump(dest/'checks.json',dict(inputs=pin(files),source=SOURCE,model=version('tess-point'),past=checks,
         table=sha(path),layout=layout,rows=len(rows),in_field=count,consistent=exact))


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    run(**vars(cli.parse_args()))

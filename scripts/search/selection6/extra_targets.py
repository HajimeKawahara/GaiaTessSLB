"""Build a disjoint supplement to guarantee coverage of bright edge-on non-NSS orbits."""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import shutil

import numpy as np
from astropy.io import fits
from scripts.search.selection3_review import clean,write_table
from . import ROOT, OUT, SAMPLES, BATCH, FITS, load, dump, sha
from . import prepare
from .extra import broad,bh_table,MAIN
from .orbits import DRAWS,TCB_RATE,sample
from .prior import baseline


def candidates():
    extended=load(OUT/'extra_archive.json')
    assert extended['main_archive']==sha(MAIN/'archive.json')
    assert extended['extra_index_sha256']==sha(OUT/'extra_rows.npy')
    known=baseline()
    black=bh_table()
    with (MAIN/'targets.csv').open() as f:
        main={r['source_id'] for r in csv.DictReader(f)}
    with fits.open(FITS) as h:
        d=h[1].data.view(np.recarray)
        mask=broad(d)
        ids=d['source_id'].astype('i8')
        indices={str(ids[i]):int(i) for i in np.flatnonzero(mask|np.isin(
            ids,[int(x) for x in black])) if str(ids[i]) not in main}
    for root,files in [(MAIN,load(MAIN/'archive.json')['responses']),(OUT,extended['extra_responses'])]:
        for group,digest in files.items():
            path=root/'archive'/(group+'.csv')
            assert sha(path)==digest
            grouped=defaultdict(list)
            with path.open() as f:
                for row in csv.DictReader(f):
                    if row['source_id'] in indices:
                        grouped[row['source_id']].append(row)
            for sid,rows in grouped.items():
                i=indices.pop(sid)
                nss=prepare.nss(rows)
                if nss['nss_astro'] and sid not in black:
                    continue
                assert all(r['ref_epoch']=='2017.5' and all(r[k]==rows[0][k] for k in
                           ('mass_flame','radius_flame')) for r in rows)
                prior=known.get(int(sid),dict(prior=0,prior_searched=0,prior_tic='',prior_period_days=None))
                item=dict(source_id=sid,row_index=i,**nss,**prior,
                          bh_table_name=black.get(sid,{}).get('name',''),in_bright_parent=bool(mask[i]))
                yield item,rows
    assert not indices


def one(args):
    base,star=args
    r=prepare.TABLE[base['row_index']]
    sid=base['source_id']
    assert int(sid)==r['source_id']
    valid=bool(star['mass_flame'] and star['radius_flame'] and
               .3<float(star['mass_flame'])<30 and .2<float(star['radius_flame'])<20)
    if not valid:
        star=dict(mass_flame=1.,radius_flame=1.)
    z=sample(r,star)
    p=float(r['period_days'])*TCB_RATE
    m=float(star['mass_flame'])
    radius=float(star['radius_flame'])
    f=float(r['mass_function_msun'])
    g=float(r['phot_g_mean_mag'])
    m2=prepare.mass(f,m)
    if not valid:
        for k in ['usable','usable_wd','usable_nsbh']:
            z[k][:]=False
    good=z['usable']
    geom=z['detached'] & (z['impact']<1)
    fallback=not good.any()
    if fallback:
        where=z['detached']
        width=np.median(z['duration_central'][where] if where.any() else z['duration_central'])
        amp=0.
        if m2>200:
            width=p/np.pi*radius*.00465046726/((m+1.2)*(p/365.25)**2)**(1/3)
    else:
        width=np.median(z['duration'][good])
        amp=np.median(z['amplitude'][good])
    assert np.isfinite(width) and width>0
    noise=.0004*10**(.2*(g-10.5))
    snr=amp/noise*np.sqrt(width*48*max(1,50/p))
    score=good.mean()*min(1,50/p)*min(1,(snr/8)**2)
    fn=SAMPLES/(sid+'.npz')
    np.savez(fn,**z)
    return clean(dict(base,g_mag=g,period_days=p,flag_bits=int(r['flag_bits']),
                 inclination_deg=float(r['inclination_deg']),inclination_error_deg=float(r['sigma_inclination_deg']),
                 primary_scale='FLAME' if valid else 'solar_filter_only',
                 primary_mass_msun=m if valid else None,primary_radius_rsun=radius if valid else None,
                 m2_dark=m2 if valid else None,white_draws=int(sum(z['usable_wd'])),
                 massive_draws=int(sum(z['usable_nsbh'])),rough_repeated_snr=snr,
                 transit_positive_fraction=good.mean(),ra=float(r['ra']),dec=float(r['dec']),
                 mode='OpenOrbit',catalogue='OpenOrbit v2.4',solution_type='Orbital',
                 channel='bh_table' if base['bh_table_name'] else 'no_astro_extended',
                 period_error_days=float(r['sigma_period_days'])*TCB_RATE,eccentricity=float(r['eccentricity']),
                 primary_logg=float(r['logg']),parallax_snr=float(r['parallax_over_error']),
                 a0_snr=float(r['a0_over_error']),mass_function_msun=f,m2_min_msun='',
                 lens_hypothesis='WD or massive dark lens',physical_draw_fraction=len(good)/(2*DRAWS),
                 gaia_geometry_fraction=geom.mean(),duration_fallback=fallback,duration_days=width,
                 pulse_ppm=amp*1.e6,preliminary_score=score,orbit_key=sid,
                 orbit_sample_path=str(fn.relative_to(ROOT)),sample_sha256=sha(fn),control_tic=''))


def run(workers):
    assert OUT!=MAIN and not (OUT/'run_manifest.json').exists()
    SAMPLES.mkdir(exist_ok=True,parents=True)
    tasks=list(candidates())
    print('Supplement targets',len(tasks),flush=True)
    selected=[]
    with ProcessPoolExecutor(workers,initializer=prepare.initialize) as pool:
        for j,target in enumerate(pool.map(one,[(a,b[0]) for a,b in tasks],chunksize=32),1):
            selected.append(target)
            if j%2000==0:
                print('Prepared',j,flush=True)
    path=OUT/'archive/supplement.csv'
    write_table(path,[r for a,v in tasks for r in v])
    dump(OUT/'archive.json',dict(main=sha(MAIN/'archive.json'),extension=sha(OUT/'extra_archive.json'),
                                responses={'supplement':sha(path)}))
    selected.sort(key=lambda r:(not r['bh_table_name'],r['nss_class']!='none',-r['preliminary_score'],int(r['source_id'])))
    rows={r['source_id'] for r in selected}
    assert len(rows)==len(selected)
    with (MAIN/'targets.csv').open() as f:
        main={r['source_id'] for r in csv.DictReader(f)}
    assert rows.isdisjoint(main)
    assert set(bh_table())&(main|rows)=={k for k,v in bh_table().items() if v['in_catalog']=='1'}
    info=load(OUT/'extra_archive.json')
    assert len([r for r in selected if r['in_bright_parent'] and not r['nss_astro']])==sum(
        v for k,v in info['counts'].items() if not k.startswith('bright_'))
    write_table(OUT/'targets.csv',selected)
    def tally(group):
        return dict(total=len(group),prior=Counter(r['prior'] for r in group),
                    nss=Counter(r['nss_class'] for r in group),channels=Counter(r['channel'] for r in group),
                    long=sum(r['period_days']>1000 for r in group),short=sum(r['period_days']<50 for r in group),
                    low_axis_or_parallax=sum(min(r['parallax_snr'],r['a0_snr'])<=10 for r in group),
                    flagged=sum(bool(r['flag_bits']) for r in group))
    # No concurrent pilot writer for the supplement.
    (OUT/'pilot').mkdir(exist_ok=True)
    (OUT/'pilot/stars.csv').write_text('source_id,control_tic\n')
    shutil.copyfile(MAIN/'local_snr.so',OUT/'local_snr.so')
    summary=dict(batch=BATCH,targets=len(rows),targets_sha256=sha(OUT/'targets.csv'),
                 selection=tally(selected),new=tally([r for r in selected if not r['prior']]),
                 prior_photometry=sum(int(r['prior_searched'])>0 for r in selected),
                 archive_sha256=sha(OUT/'archive.json'),extra_sha256=sha(OUT/'extra_archive.json'),
                 main=sha(MAIN/'selection.json'),draws=DRAWS)
    dump(OUT/'selection.json',summary)
    print(summary,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=8)
    run(parser.parse_args().workers)

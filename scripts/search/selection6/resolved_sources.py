"""Select nearby DR4 sources without inspecting their time series.

Include the two nearest neighbours and the three brightest in RP
within 42 arcsec (G if RP is missing). Inspect the two principal
timing cases, several suspected blends and the three non-reference
anchor seeds with a repeated signal in the fixed-clock fits.
"""
import argparse
from collections import Counter
from unittest.mock import patch

from . import CAT,OUT,sha
from . import gaia_light as light,direct_fields,flags
from .census import source
from .epoch_checks import pin

FIELDS=('274625582','382302753','233168175','232617745','193869596','353782850',
        '425703690','176040805','408388950','387454727','245824425','220413254')
STORE=OUT/'resolved_gaia'
QUERY="""SELECT u.source_id,x.non_single_star,x.has_epoch_rv,x.has_epoch_photometry,
x.phot_variable_flag,x.phot_variable_score,x.phot_variable_best_class
FROM tap_upload.sel AS u JOIN gaiadr4.all_source_flags AS x ON u.source_id=x.source_id"""


def fields(pins):
    tests={q['tic_id'] for q in source(CAT/'anchor_repeats.csv.gz',pins)
           if q['strong_seed']=='True' and q['retest']=='True' and not q['control_tic']}
    assert tests==set(FIELDS[-3:])
    stars={r['tic_id']:r for r in source(CAT/'census.csv.gz',pins) if r['tic_id'] in FIELDS}
    assert len(stars)==len(FIELDS)
    for tic in FIELDS:
        star=stars[tic]
        data=direct_fields.read(star,pins)
        def mag(r):
            return float(r['phot_rp_mean_mag'] or r['phot_g_mean_mag'] or 99.)
        near=[r for r in data[1:] if float(r['separation_deg'])*3600.<=42.]
        bright=sorted(near,key=mag)
        assert near
        for j,row in enumerate(near,1):
            k=bright.index(row)+1
            if j>2 and k>3:
                continue
            record=dict(tic_id=tic,parent=star['source_id'],field_size=len(near),
                        by_distance=j,by_magnitude=k,**row)
            for band in ('g','rp'):
                key='phot_'+band+'_mean_mag'
                if data[0][key] and row[key]:
                    record[band+'_ratio']=10.**(.4*(float(data[0][key])-float(row[key])))
            yield record


def selected(pins,fetch=False):
    stars=list(fields(pins))
    ids=[r['source_id'] for r in stars]
    assert len(set(ids))==len(ids)
    primary={r['source_id'] for r in source(OUT/'gaia_light/flags.csv',pins)}
    assert primary.isdisjoint(ids)
    dest=STORE/'neighbours.csv'
    if fetch:
        STORE.mkdir(exist_ok=True,parents=True)
    else:
        assert dest.is_file() and dest.with_suffix('.json').is_file()
    with patch.multiple(flags,QUERY=QUERY,FOLDER=STORE):
        info=flags.collect(('neighbours',ids))
    pin(pins,dest)
    pin(pins,dest.with_suffix('.json'))
    results={r['source_id']:r for r in info}
    assert set(ids)==results.keys()
    for q in stars:
        q.update(results[q['source_id']])
        assert q['has_epoch_photometry'].lower() in ('true','false')
    return stars


def bundles(pins):
    with patch.multiple(light,STORE=STORE,AREA=STORE/'bundles'):
        return {sid:data for sid,data,_ in light.bundles(pins)}


def run(flags_only,fetch,check):
    stars=selected({},fetch or flags_only)
    print('Nearby sources',len(stars),Counter(r['has_epoch_photometry'] for r in stars),flush=True)
    print('Class',Counter(r['phot_variable_best_class'] for r in stars),flush=True)
    if flags_only:
        return
    with patch.multiple(light,STORE=STORE,AREA=STORE/'bundles',requested=lambda *_:stars):
        if fetch:
            light.AREA.mkdir(exist_ok=True)
        light.acquire(fetch,None,8,3)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--flags-only',action='store_true')
    mode.add_argument('--fetch',action='store_true')
    mode.add_argument('--check',action='store_true')
    run(**vars(parser.parse_args()))

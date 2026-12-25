"""Verify and retain the preliminary NSS orbits used in the Gaia DR4 LIA.

The RVS table is separate from the final NSS tables. It inherits the
astrometric period, phase, eccentricity and periastron argument and
therefore cannot serve as independent evidence for the final orbit.
"""
import argparse
from collections import Counter
from unittest.mock import patch

from . import OUT,CAT,dump,sha
from . import archive_periods as tap
from .catalog import write
from .census import source,BATCH
from .roster import BATCHES

STORE=OUT/'lia_archive'
ORBIT=('rv_nb_combined_transits rv_nb_deblended_transits period period_error '
       't_periastron t_periastron_error arg_periastron arg_periastron_error '
       'eccentricity eccentricity_error inclination inclination_error semi_amplitude_primary semi_amplitude_primary_error '
       'center_of_mass_velocity center_of_mass_velocity_error max_line_integral max_line_integral_error').split()
FIELDS=['source_id']+ORBIT
QUERY=('SELECT u.source_id,'+','.join('r.'+k for k in ORBIT)+
       ' FROM tap_upload.sel AS u LEFT OUTER JOIN gaiadr4.rvs_two_body_orbit AS r ON u.source_id=r.source_id')


def references(pins):
    # The enrichment queries already include the archive reference epoch.
    # Avoid a second join with gaia_source in the synchronous service.
    ref={}
    for base in list(BATCHES.values())+[BATCH[sample][1] for sample in ('edge','faint')]:
        for path in sorted((base/'archive').glob('*.csv')):
            for row in source(path,pins):
                sid=row['source_id']
                epoch=row['ref_epoch']
                if epoch:
                    assert ref.setdefault(sid,epoch)==epoch
    return ref


def groups(pins):
    stars={r['source_id']:r for r in source(CAT/'census.csv.gz',pins)}
    data=tap.collect(sorted(stars,key=int),'crossmatch',pins)
    keep={k for k,group in data.items() if any(v['rvs_period'] for v in group)}
    special={k for k in keep if stars[k]['no_astro_two_body']=='True' or stars[k]['control_tic']}
    assert len(keep)==23530 and len(special)==3499
    yield stars,data,sorted(special,key=int)
    yield stars,data,sorted(keep-special,key=int)


def run(fetch,smoke,first):
    assert not first or fetch or smoke
    dest=OUT/'smoke/lia_archive' if smoke else STORE
    pins={}
    entries=[]
    ref=references(pins)
    for stars,baseline,ids in groups(pins):
        with patch.multiple(tap,FIELDS=FIELDS,QUERY=QUERY,STORE=STORE/'queries'):
            data=tap.collect(ids,'lia',pins,fetch)
        for sid in ids:
            earlier={r['rvs_period'] for r in baseline[sid] if r['rvs_period']}
            assert earlier=={r['period'] for r in data[sid]}
            assert len(data[sid])==1
            assert ref[sid]=='2017.5'
            for key,name in [('rvs_e','eccentricity'),('rvs_k','semi_amplitude_primary'),
                             ('rvs_period_error','period_error')]:
                assert all(v[key]==data[sid][0][name] for v in baseline[sid] if v['rvs_period'])
            star=stars[sid]
            keys=('tic_id','sample','control_tic','no_nss_solution','no_astro_two_body','new_source','flag_bits')
            entries.append(dict(data[sid][0],ref_epoch=ref[sid],**{k:star[k] for k in keys},openorbit_days=star['period_days']))
        print('Combined',len(entries),flush=True)
        if first:
            break
    stats=dict(rows=len(entries),reference=Counter(v['ref_epoch'] for v in entries),
               absent=sum(v['no_nss_solution']=='True' for v in entries),
               negative_k=sum(float(v['semi_amplitude_primary'])<0 for v in entries),
               nulls={k:sum(not v[k] for v in entries) for k in FIELDS})
    print(stats,flush=True)
    if not fetch:
        dest.mkdir(exist_ok=True,parents=True)
        path=(dest if smoke else CAT)/'lia_catalog.csv.gz'
        entries.sort(key=lambda v:int(v['source_id']))
        write(path,entries)
        dump(dest/'checks.json',dict(inputs=pins,files={path.name:sha(path)},summary=stats))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--fetch',action='store_true')
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--first',action='store_true')
    run(**vars(cli.parse_args()))

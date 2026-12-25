"""Reconcile the two disjoint Selection 6 lists and the exact Selections 1–5 IDs."""
from collections import Counter
import csv

from . import OUT,ROOT,CONTROL,CAT,EVIDENCE,dump,load,sha
from .extra import bh_table
from .prior import baseline
from scripts.search.selection3_review import write_table

EXT=ROOT/'results/selection6_supplement_20261223'
BATCHES={'primary':OUT,'supplement':EXT}
OTHERS=('paired_with','paired_with_supp','secondary_of','secondary_of_supp')
KEEP=('source_id','row_index','prior','prior_searched','prior_period_days','prior_tic',
      'channel','flag_bits','g_mag','ra','dec','period_days','period_error_days','eccentricity',
      'inclination_deg','inclination_error_deg','parallax_snr','a0_snr','primary_logg',
      'primary_scale','primary_mass_msun','primary_radius_rsun','m2_dark','mass_function_msun',
      'pulse_ppm','duration_days','duration_fallback','transit_positive_fraction','gaia_geometry_fraction',
      'white_draws','massive_draws','nss_astro','nss_two_body','nss_acceleration','nss_multiple',
      'nss_class','control_tic')


def records(file):
    with file.open(newline='') as f:
        yield from csv.DictReader(f)


def index(file,key='source_id'):
    table={}
    for row in records(file):
        k=row[key]
        assert k and k not in table
        table[k]=row
    return table


def verify(file,info,key='sha256'):
    assert file.exists() and sha(file)==load(info)[key]


def merge(star,flag,other,bh_name):
    nss=star['nss_class']
    assert bool(other)==(nss=='none')
    pair=any(other.get(k) for k in OTHERS)
    extra=bool(other.get('vim') or other.get('trend') or pair)
    absent=bool(nss=='none' and not extra)
    quiet=absent and not other.get('number_of_pairs') and flag['non_single_star']=='0'
    if other:
        assert int(other['non_single_star'])==int(flag['non_single_star'])
        assert quiet==(other['quiet']=='True')
    no_astro=star['nss_astro']=='False'
    no_accel=no_astro and star['nss_acceleration']==star['nss_multiple']=='False'
    first={k:star[k] for k in KEEP}
    first.update(bh_table_name=bh_name,prior_photometry=int(star['prior_searched'])>0,
        new_source=star['prior']=='0',no_astro_two_body=no_astro,no_astro_multiple_or_acceleration=no_accel,
        no_nss_solution=absent,no_nss_solution_or_multiplicity=bool(quiet),
        non_single_star=int(flag['non_single_star']),epoch_rv_flag=flag['has_epoch_rv'],
        epoch_astrometry_flag=flag['has_epoch_astrometry'],variability_flag=flag['phot_variable_flag'],
        variability_class=flag['phot_variable_best_class'],other_resolved_pair=pair if other else '',
        other_multiplicity_pairs=other.get('number_of_pairs',''),
        other_vim=other.get('vim',''),other_spectroscopic_trend=other.get('trend',''))
    if star['prior_period_days']:
        first['relative_period_change']=float(star['period_days'])/float(star['prior_period_days'])-1.
    p=float(star['period_days'])
    i=abs(90.-float(star['inclination_deg']))
    err=float(star['inclination_error_deg'])
    first['bright_edge_no_astro']=bool(no_astro and float(star['g_mag'])<14 and
        float(star['primary_logg'] or -99)>=3.5 and .4999999<=p<3000 and i<10 and err<10
        and (err<5 or i<=3*err or p<50))
    return first


def count(rows):
    x=Counter()
    for r in rows:
        x['targets']+=1
        x['prior']+=int(r['prior']!='0')
        x['flagged']+=int(r['flag_bits']!='0')
        x['flag_zero']+=int(r['non_single_star']==0)
        x['no_six_entries']+=int(r['nss_class']=='none')
        x['no_two_body']+=int(not r['nss_two_body'])
        x['over_1000_days']+=int(float(r['period_days'])>1000)
        x['short']+=int(float(r['period_days'])<50)
        x['faint']+=int(float(r['g_mag'])>=14)
        x['solar_filter_only']+=int(r['primary_scale']!='FLAME')
        x['period_diff_1pct']+=int(abs(r.get('relative_period_change',0.))>.01)
        x['period_diff_5pct']+=int(abs(r.get('relative_period_change',0.))>.05)
        for key in ['prior_photometry','new_source','no_astro_two_body','no_astro_multiple_or_acceleration',
                    'no_nss_solution','no_nss_solution_or_multiplicity','bright_edge_no_astro']:
            x[key]+=int(r[key])
    return dict(x)


def run():
    CAT.mkdir(exist_ok=True,parents=True)
    EVIDENCE.mkdir(exist_ok=True,parents=True)
    previous=baseline()
    black=bh_table()
    rows=[]
    digests={}
    seen=set()
    for part,base in BATCHES.items():
        verify(base/'targets.csv',base/'selection.json','targets_sha256')
        verify(base/'flags.csv',base/'flags.json')
        verify(base/'other_nss.csv',base/'other_nss.json','output_sha256')
        flags=index(base/'flags.csv')
        extras=index(base/'other_nss.csv')
        for star in records(base/'targets.csv'):
            sid=star['source_id']
            assert sid not in seen and str(int(sid))==sid
            seen.add(sid)
            old=previous.get(int(sid),{})
            assert str(old.get('prior',0))==star['prior']
            assert int(old.get('prior_searched',0))==int(star['prior_searched'])
            row=merge(star,flags.pop(sid),extras.pop(sid,{}),black.get(sid,{}).get('name',''))
            rows.append(dict(source_id=sid,sample=part,**{k:v for k,v in row.items() if k!='source_id'}))
            digests[sid]=star['sample_sha256']
        assert not flags and not extras
    prior=load(OUT/'selection.json')
    extended=load(EXT/'extra_archive.json')
    assert set(black)&seen=={k for k,v in black.items() if v['in_catalog']=='1'}
    assert set(CONTROL)<=set(map(int,seen))
    rows.sort(key=lambda r:int(r['source_id']))
    total=count(rows)
    assert total['bright_edge_no_astro']==extended['counts']['bright_without_orbit']
    assert total['targets']==sum(load(base/'selection.json')['targets'] for base in BATCHES.values())
    assert total['no_nss_solution']==sum(r['new_source'] and r['no_nss_solution'] for r in rows)
    assert total['prior']+total['new_source']==total['targets']
    write_table(CAT/'targets.csv',rows)
    table=index(CAT/'targets.csv')
    assert set(table)==seen
    overlap=index(OUT/'prior_overlap.csv')
    assert seen.intersection(overlap)=={r['source_id'] for r in rows if r['prior']!='0'}
    # Retain the full release overlap, including sources outside the target lists.
    write_table(CAT/'prior_overlap.csv',[dict(r,in_selection6=sid in seen) for sid,r in overlap.items()])
    dump(OUT/'samples.json',digests)
    summary=dict(total=total,new=count(r for r in rows if r['new_source']),
           prior_sources=count(r for r in rows if not r['new_source']),
           primary=count(r for r in rows if r['sample']=='primary'),
           supplement=count(r for r in rows if r['sample']=='supplement'),
           without_nss_solution=count(r for r in rows if r['no_nss_solution']),
           by_prior=Counter(r['prior'] for r in rows),by_channel=Counter(r['channel'] for r in rows),
           nss_class=Counter(r['nss_class'] for r in rows),prior_history=prior['prior'],
           prior_searched=prior['prior_photometry'],catalogue_overlap=len(overlap),
           overlap_searched=prior['overlap_searched'],bh_fits=len(set(black)&seen),
           sha256={str(f.relative_to(ROOT)):sha(f) for f in
                   (CAT/'targets.csv',CAT/'prior_overlap.csv',OUT/'samples.json')})
    dump(EVIDENCE/'selection.json',summary)
    print(total,flush=True)


if __name__=='__main__':
    run()

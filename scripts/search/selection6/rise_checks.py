"""Apply one set of follow-up checks to the 19 positive no-NSS wide-survey triggers.

Preserve the original signed rule and the physical clock in separate
columns. Use the sampled and free-phase panels. The wider comparison stars lack the same follow-up. A clock has to meet
each test in a sequence on its own. A pass on a different clock of the
same star cannot complete the sequence. No check establishes detection.
"""
import argparse
from collections import Counter,defaultdict
import math

from . import CAT,OUT,sha,dump,wide_findings as wide,pulse_review as pr
from .arc_review import number
from .catalog import write
from .census import source

BASIC=('source_id tic_id sample control_tic new_source previous_selection no_nss_solution '
       'no_astro_two_body flag_bits g_mag total_sectors no_nss_solution_or_multiplicity').split()
RULE=('test_id sign statistic period_days center_btjd duration_days measured positive ppm error z drop1 away '
      'score tail all_ge all_tail no_nss_ge no_nss_tail away_pass model m2 expected ratio moment matched').split()
CCD='visits positive paired common_mean common_peak common_up ppm error z chi2 peak_sector drop'.split()
EXTRA=('ccd_repeat matched_motion stable_image with_scale checked_motion clean_flags quiet_scale '
       'quiet_clean flagged_orbit alternate_dip').split()
STEPS=wide.FLAGS+tuple(EXTRA)


def unique(items,key):
    out={}
    for r in items:
        k=key(r)
        assert k not in out,k
        out[k]=r
    return out


def annotate(r):
    wide.flags(r)
    v=lambda k:number(r,k)
    n=v('quiet_visits')
    r['ccd_repeat']=(n>=2 and v('quiet_positive')>=max(2.,.6*n) and v('quiet_z')>=3.
                     and v('quiet_drop')>=2.)
    r['matched_motion']=v('moving_tests')>0
    r['checked_motion']=(r['matched_motion'] and v('moving_tests')==v('projection_measured'))
    r['flagged_orbit']=int(r['flag_bits'])!=0
    # Keep the stages conditional on the same clock.
    r['stable_image']=r['persistent'] and r['deblended'] and r['exterior'] and r['spatial'] and not r['lost']
    r['with_scale']=r['stable_image'] and r['central'] and r['scale']
    assert r['with_scale']==r['survives']
    r['clean_flags']=r['with_scale'] and not r['flagged_orbit']
    r['quiet_scale']=r['with_scale'] and r['ccd_repeat']
    r['quiet_clean']=r['quiet_scale'] and not r['flagged_orbit']


def inventory(pins):
    index=lambda records:unique(records,lambda r:r['test_id'])
    read=lambda fn:source(CAT/fn,pins)
    tests=list(read('wide_clocks.csv.gz'))
    passed=[v for v in tests if v['pass_cuts']=='True']
    ids={q['source_id'] for q in passed if q['sign']=='1'}
    dips=Counter(q['source_id'] for q in passed if q['sign']=='-1')
    triggers=index(q for q in passed if q['sign']=='1' and q['no_nss_solution']=='True')
    bias=index(read('wide_bias_tests.csv.gz'))
    dirs=['rise']
    links=unique((r for name in dirs for r in read(name+'_detector_links.csv.gz')),lambda r:r['trigger'])
    assert links.keys()==triggers.keys()
    quiet=unique((r for name in dirs for r in read(name+'_detector_summary.csv.gz')
                  if r['regression']=='trained'),lambda r:(r['clock'],r['subset']))
    finals={}
    for name,file in [('pair','pair_findings.csv'),('pulse','pulse_review.csv.gz')]:
        finals[name]=index(read(file))
    tracks=defaultdict(list)
    for v in read('track_review.csv.gz'):
        if v['sample_test'] in ('sampled','paired'):
            tracks[v['event_id']].append(v)
    assert len(ids)==139
    for key,item in triggers.items():
        ref=links[key]
        code,panel=ref['clock'],ref['panel']
        old=finals[panel][code]
        b=bias[key]
        assert item['statistic']==ref['method']
        for k in ['source_id','tic_id','sign']:
            assert item[k]==b[k]==old[k]
        for k in ['period_days','center_btjd','duration_days','ppm']:
            assert math.isclose(float(item[k]),float(old[k]),abs_tol=1.e-8,rel_tol=1.e-10)
        r={k:item.get(k,'') for k in BASIC+RULE}
        r.update(clock=code,panel=panel,cycles=old['cycles'],epochs=old['n_epochs'],
                 kind='single' if int(old['n_epochs'])==1 else 'repeat',
                 dip_rules=dips[r['source_id']],alternate_dip=dips[r['source_id']]>0)
        pr.transfer(r,b,'bias_',wide.BIAS)
        for k,v in old.items():
            if k.startswith(('projection_','deblended_','orbit_','loc_','sky_','moving_')):
                r[k]=v
        if panel!='wide':
            events=tracks[code]
            assert (len(events)==int(r.get('projection_measured') or 0)
                                and all(v['source_id']==r['source_id'] for v in events))
            r['moving_tests']=len(events)
            if events:
                for label in ('near','directed','attenuated','persists','imaged'):
                    r['moving_'+label]=sum(v[label]=='True' for v in events)
                r['moving_names']=' | '.join(sorted({v['moving_name'] for v in events if v.get('moving_name')}))
        for subset in ('all','quiet'):
            value=quiet.get((code,subset))
            pr.transfer(r,value,subset+'_',CCD)
        annotate(r)
        yield r


def compact(items):
    group=defaultdict(list)
    for r in items:
        group[r['source_id']].append(r)
    for entries in group.values():
        ref=entries[0]
        assert all(all(r[k]==ref[k] for k in BASIC) for r in entries)
        labels={k:any(r[k] for r in entries) for k in STEPS}
        ids=lambda seq:' '.join(sorted({v['clock'] for v in seq}))
        yield dict(**{k:ref[k] for k in BASIC},rules=len(entries),clocks=len({v['clock'] for v in entries}),
                   dip_rules=ref['dip_rules'],methods=' '.join(sorted({v['statistic'] for v in entries})),
                   **labels,keys=ids(entries),stable_keys=ids(r for r in entries if r['stable_image']),
                   scaled_keys=ids(r for r in entries if r['with_scale']),
                   quiet_keys=ids(r for r in entries if r['quiet_scale']))


def counts(stars):
    for label,key in [('no_nss',lambda q:True),('no_flags',lambda q:not q['flagged_orbit']),
                      ('with_flags',lambda q:q['flagged_orbit'])]:
        subset=[r for r in stars if key(r)]
        yield dict(group=label,stars=len(subset),rules=sum(v['rules'] for v in subset),
                   clocks=sum(v['clocks'] for v in subset),
                   **{k:sum(bool(q[k]) for q in subset) for k in STEPS})


def run(smoke):
    root=(OUT/'smoke' if smoke else OUT)/'rise_checks'
    root.mkdir(parents=True,exist_ok=True)
    pins={}
    checks=list(inventory(pins))
    stars=list(compact(checks))
    stats=list(counts(stars))
    assert len(stars)==19
    assert len(checks)==28
    files={}
    for name,values in [('rise_checks.csv',checks),('rise_sources.csv',stars),('rise_counts.csv',stats)]:
        path=(root if smoke else CAT)/name
        write(path,values)
        files[name]=sha(path)
    summary=dict(stars=len(stars),rules=len(checks),clocks=sum(v['clocks'] for v in stars),groups=stats)
    dump(root/'checks.json',dict(inputs=pins,files=files,summary=summary))
    for z in stats:
        print(z['group'],*[k+'='+str(z[k]) for k in
              ('stars','rules','clocks','image','persistent','stable_image','with_scale','quiet_scale',
               'quiet_clean','single_timed')],flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    run(**vars(cli.parse_args()))

"""Combine the physically scaled pulses, timing checks and deblended fits.

Give both signs and keep unmeasured trials. An empirical rotation count
refers to the image sample and the tested grid. The cuts below organize
follow-up and are neither a detection rule nor an adoption criterion.
Heights from lens_search are physical fluxes. Heights for the supplementary
Matérn fits are positive in the direction under test.
"""
import argparse
from collections import Counter
import math

from . import CAT,OUT,sha,dump
from .arc_review import ORBIT,PHOT,SCALE,describe,number
from .catalog import write
from .census import source

META=('source_id tic_id control_tic no_nss_solution new_source sample previous_selection g_mag '
      'flag_bits nss_two_body primary_mass_msun primary_radius_rsun').split()
REC=('groups trials score ge tail comparison eligible tested seasons gain strongest remaining gain_ge '
     'gain_tail rest_ge rest_tail normalized_tail held_ppm held_error held_z held_drop1 held_away '
     'held_positive held_measured held_sectors matching').split()
PULSE=('test_id prediction node period_days center_btjd duration_days impact model expected mahalanobis2 '
       'visits cycles measured positive ppm error z peak best drop1 away chi2 score ge tail '
       'total trim other largest').split()
STAGES=('available','tail05','clock9','red_repeat','stable_pair','consistent','sides1','sides2',
        'joint_repeat','held05','multi','baseline','scaled','forecast','group05','central9',
        'opposed','deep_reverse')


def cuts(row):
    # Apply the same comparisons as the earlier detector search.
    row['score_tail']=row['gain_tail']
    describe(row)
    del row['score_tail']
    def passed(k,x):
        return number(row,k)>=x
    def atmost(k,x):
        return 0.<=number(row,k)<=x
    row['group05']=atmost('forecast_group_tail',.05)
    row['multi']=(passed('measured',3.) and passed('z',3.) and
                  passed('drop1',2.) and passed('away',2.))
    row['baseline']=bool(row['consistent'] and row['sides1'] and row['multi'])
    if number(row,'error')>0.:
        row['signed_peak_ratio']=float(row['sign'])*float(row['ppm'])/float(row['expected'])
        row['difference_sigma']=(float(row['sign'])*float(row['ppm'])-float(row['expected']))/float(row['error'])
    row['scaled']=row['baseline'] and .33<=number(row,'signed_peak_ratio')<=3.
    row['forecast']=(row['scaled'] and row['tail05'] and row['held05']
                     and passed('held_measured',3.) and passed('held_z',3.) and passed('held_drop1',2.))


def records(preview,pins):
    def collect(stage,f):
        return source((OUT/'smoke'/stage if preview else CAT)/f,pins)
    def keyed(stage,f,fields):
        entries=list(collect(stage,f))
        data={tuple(item[k] for k in fields.split()):item for item in entries}
        assert len(data)==len(entries)
        return data
    guide=keyed('arc_review','arc_review.csv','source_id sign')
    stars=keyed('lens_search','lens_sources.csv.gz','source_id')
    fits=keyed('lens_search','lens_fits.csv.gz','source_id sign rule')
    held=keyed('lens_forecast','lens_forecasts.csv.gz','test_id')
    orbits=keyed('lens_orbits','lens_orbits.csv','test_id')
    shapes=keyed('lens_shapes','lens_shapes.csv.gz','test_id sample mode')
    paired=keyed('lens_shapes','lens_pairs.csv.gz','test_id')
    population={(r['source_id'],r['polarity'],r['metric']):r
                for r in collect('lens_population','lens_population.csv.gz')
                if r['sample']=='nonreference' and r['polarity']!='either'}
    assert len(guide)==2*len(stars) and held.keys()==orbits.keys()==paired.keys()
    assert len(fits)==2*len(held) and len(shapes)==4*len(held)
    for s in source(CAT/'census.csv.gz',pins):
        sid=s['source_id']
        if (sid,) not in stars:
            continue
        star=stars[sid,]
        for sign in ('1','-1'):
            legacy=guide[sid,sign]
            row={k:s[k] for k in META}
            row.update(sign=sign,available=star['tested']=='True',images=star['images'],usable=star['curves'],
                       hypotheses=star['branches'],catalog_period=s['period_days'])
            for k in ('rank_test_id','rank_period_days','rank_family_tail','rank_red_snr','rank_solo_pc4_snr',
                      'test_id','period_days','tail','score_tail','projected_z','consistent','sides1'):
                row['image_'+k]=legacy.get(k)
            if not row['available']:
                assert (sid,sign,'repeat') not in fits
                yield row
                continue
            choice=fits[sid,sign,'repeat']
            inverse=fits[sid,str(-int(sign)),'repeat']
            k=choice['test_id']
            m=inverse['test_id']
            check=held[k,]
            model=orbits[k,]
            pair=paired[k,]
            assert pair['reverse']==m and check['sign']==model['sign']==sign
            assert all(model[n]==choice[n] for n in ('source_id','period_days','center_btjd','duration_days'))
            row.update({col:choice[col] for col in PULSE})
            for col in REC:
                row[('forecast_' if col in ('ge','score','trials','tail','eligible') else '')+col]=check.get(col)
            for col in ORBIT:
                row[col]=model.get(col)
            for col in PHOT:
                row[col]=pair.get(col)
            row.update({'reverse_'+n:inverse.get(n) for n in ('test_id','period_days','center_btjd','duration_days',
                        'ppm','error','z','drop1','score','tail','expected')})
            for name in ('adjusted_ppm','adjusted_error','adjusted_z','adjusted_drop'):
                row['reverse_'+name]=paired[m,].get(name)
            for part,pref in [('full',''),('held','held_')]:
                for mode,label in [('projection','projected_'),('deblended','separated_')]:
                    result=shapes[k,part,mode]
                    for col in SCALE:
                        row[pref+label+col]=result.get(col)
            for n in ('amplitude','error','z','drop1'):
                row['reverse_projected_'+n]=shapes[m,'full','projection'].get(n)
            pol='rise' if sign=='1' else 'dip'
            for kind in ('repeat','forecast','remaining','joint'):
                ref=population.get((sid,pol,kind),{})
                for n in ('group_ge','group_tail','rank','eligible','dips','rises'):
                    label='members' if n=='eligible' else n
                    row[kind+'_'+label]=ref.get(n)
            cuts(row)
            yield row


def run(preview,smoke):
    assert smoke or not preview
    root=(OUT/'smoke' if smoke else OUT)/'lens_review'
    root.mkdir(exist_ok=True,parents=True)
    pins={}
    data=list(records(preview,pins))
    counts=[]
    for tag,field in [('all',None),('reference','control_tic'),('other','control_tic'),
                      ('new','new_source'),('no_nss','no_nss_solution')]:
        for sign in ['1','-1']:
            subset=[r for r in data if r['sign']==sign and
                    (not field or (tag=='reference' and r[field]) or (tag=='other' and not r[field])
                     or (field!='control_tic' and r[field]=='True'))]
            summary={k:sum(bool(r.get(k)) for r in subset) for k in STAGES}
            counts.append(dict(sample=tag,sign=sign,stars=len(subset),**summary))
    files={}
    for fname,group in [('lens_review.csv.gz',data),('lens_counts.csv',counts)]:
        path=(root if smoke else CAT)/fname
        write(path,group)
        files[path.name]=sha(path)
    info=dict(stars=len(data)//2,signs=len(data),groups=len(counts),availability=Counter(r['available'] for r in data),
              forecast=sum(r.get('forecast',False) for r in data),matching=sum(r.get('scaled',False) for r in data))
    dump(root/'checks.json',dict(inputs=pins,summary=info,files=files))
    print(info,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preview',action='store_true')
    parser.add_argument('--smoke',action='store_true')
    run(**vars(parser.parse_args()))

"""Link every coverage-selected source to both directions of every timing test.

The binned and native tests often share the original images. Count agreement
of the winning times, never multiply tail areas. Keep two-event cases in
a separate category from the three-event and withheld-season filters.
"""
import argparse
from collections import Counter,defaultdict
import math

from . import OUT,CAT,dump,sha,lens_review as lr
from . import opportunity_population as pop
from .census import source
from .catalog import write
from .arc_review import number

EXTRA=('ranked','binned','fixed_repeat','two_events','double_scale','double_clean','shared')
GROUPS=('all','reference')+pop.GROUPS


def summary_fixed(fixed,sign):
    """For triage, report the best fixed estimate accounting for the largest visit."""
    direction='rise' if sign=='1' else 'dip'
    key=direction+'_drop'
    def estimate(r):
        return min(int(sign)*float(r['snr']),math.sqrt(2.)*int(sign)*float(r[key]))
    options=[r for r in fixed if r[key] and int(r['tested'])>=2 and float(r['delta'])<=16.
             and r['geometry']=='central' and r['velocity_mask']=='valid' and r['node']!='opposite']
    if not options:
        return dict(fixed_repeat=False,fixed_options=0)
    r=max(options,key=estimate)
    return dict(fixed_options=len(options),fixed_id=r['test_id'],fixed_mean=r['amplitude'],
                fixed_error=r['error'],fixed_snr=int(sign)*float(r['snr']),
                fixed_drop=int(sign)*float(r[key]),fixed_observed=r['tested'],fixed_score=estimate(r),
                fixed_repeat=estimate(r)>=3. and int(r['tested'])>=3)


def linked(base,chosen,other,prefix):
    if not other:
        return
    p,t,w=[float(other[k]) for k in ('period_days','center_btjd','duration_days')]
    a,c,h=[float(chosen[k]) for k in ('period_days','center_btjd','duration_days')]
    times=[c+int(v)*a for v in chosen['cycles'].split()]
    v=[abs(math.remainder(d-t,p)) for d in times]
    base[prefix+'_matching']=sum(d<=.25*(w+h) for d in v)
    base[prefix+'_largest_offset']=max(v)


def records(preview,pins,wd=False):
    prefix='wd_' if wd else 'opportunity_'
    def read(stage,name):
        main=OUT/'smoke'/(prefix+stage) if preview else CAT
        return source(main/(prefix+name),pins)
    def keyed(stage,name,keys):
        values=list(read(stage,name))
        data={tuple(v[k] for k in keys.split()):v for v in values}
        assert len(data)==len(values)
        return data
    fixed=defaultdict(list)
    if wd:
        entries={(r['source_id'],):dict(r,prior_epoch_search=r['prior']) for r in
                 source(CAT/'wd_panel.csv.gz',pins) if r['selected']=='True'}
        sampled=keyed('scan','scan_winners.csv.gz','source_id sign rule')
    else:
        entries=keyed('input','input.csv','source_id')
        ranks={(r['source_id'],r['sign']):r for r in read('ranks','rank_peaks.csv.gz') if r['chosen']=='True'}
        for r in read('flux','fixed.csv.gz'):
            fixed[r['source_id']].append(r)
        binning=keyed('lens','lens_fits.csv.gz','source_id sign rule')
    stars=keyed('native','native_sources.csv.gz','source_id')
    fits=keyed('native','native_fits.csv.gz','source_id sign rule')
    held=keyed('forecast','forecasts.csv.gz','test_id')
    orbits=keyed('orbits','orbits.csv','test_id')
    shapes=keyed('shapes','shapes.csv.gz','test_id sample mode')
    paired=keyed('shapes','pairs.csv.gz','test_id')
    population={(r['source_id'],r['polarity'],r['metric']):r
                for r in read('population','population.csv.gz')
                if r['sample']=='missing_nss' and r['polarity']!='either'}
    assert held.keys()==orbits.keys()==paired.keys()
    assert len(fits)==2*len(held) and len(shapes)==4*len(held)
    assert preview or stars.keys()==entries.keys()
    assert preview or wd or stars.keys()=={(sid,) for sid in fixed}
    for s in source(CAT/'census.csv.gz',pins):
        sid=s['source_id']
        if (sid,) not in stars:
            continue
        star=stars[sid,]
        for sign in ('1','-1'):
            row={k:s[k] for k in lr.META}
            row.update(sign=sign,available=star['tested']=='True',images=star['images'],usable=star['curves'],
                       hypotheses=star['branches'],catalog_period=s['period_days'],
                       prior_epoch_search=entries[sid,]['prior_epoch_search'],
                       window_repeat6_draws=s['window_repeat6_draws'])
            if wd:
                original=entries[sid,]
                row.update({k:original[k] for k in ('wd_repeat','wd_strong','wd_best','opportunity','added')})
                for kind,method in [('sampled','repeat'),('free','free')]:
                    result=sampled.get((sid,sign,method))
                    if result is None:
                        assert preview
                        continue
                    for col in ('test_id','period_days','center_btjd','duration_days','tail','score','ge',
                                'expected','ppm','error','z','drop1','measured','review'):
                        row[kind+'_'+col]=result[col]
            else:
                row.update(summary_fixed(fixed[sid],sign))
                rank=ranks.get((sid,sign))
                binfit=binning.get((sid,sign,'repeat'))
                row.update(ranked=bool(rank),binned=bool(binfit))
                if rank:
                    for col in ('test_id','period_days','center_btjd','duration_days','family_tail','score',
                                'fit_snr','cycles','fit_amplitude','fit_error','series'):
                        row['rank_'+col]=rank[col]
                if binfit:
                    for col in ('test_id','period_days','center_btjd','duration_days','tail','score',
                                'model','expected','ppm','error','z','drop1','measured','series'):
                        row['binned_'+col]=binfit[col]
            pol='rise' if sign=='1' else 'dip'
            for kind in (pop.WD_STATS if wd else pop.STATS):
                ref=population.get((sid,pol,kind),{})
                for n in ('group_ge','group_tail','rank','eligible','dips','rises'):
                    label='members' if n=='eligible' else n
                    row[kind+'_'+label]=ref.get(n)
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
            row.update({col:choice[col] for col in lr.PULSE})
            for col in lr.REC:
                row[('forecast_' if col in ('ge','score','trials','tail','eligible') else '')+col]=check.get(col)
            for col in lr.ORBIT:
                row[col]=model.get(col)
            for col in lr.PHOT:
                row[col]=pair.get(col)
            row.update({'reverse_'+n:inverse.get(n) for n in ('test_id','period_days','center_btjd','duration_days',
                        'ppm','error','z','drop1','score','tail','expected')})
            for name in ('adjusted_ppm','adjusted_error','adjusted_z','adjusted_drop'):
                row['reverse_'+name]=paired[m,].get(name)
            for part,pref in [('full',''),('held','held_')]:
                for mode,label in [('projection','projected_'),('deblended','separated_')]:
                    result=shapes[k,part,mode]
                    for col in lr.SCALE:
                        row[pref+label+col]=result.get(col)
            for n in ('amplitude','error','z','drop1'):
                row['reverse_projected_'+n]=shapes[m,'full','projection'].get(n)
            lr.cuts(row)
            if wd:
                linked(row,choice,sampled.get((sid,sign,'repeat')),'sampled')
                linked(row,choice,sampled.get((sid,sign,'free')),'free')
                row['shared']=row.get('sampled_matching')==int(choice['visits'])
                row['shared_free']=row.get('free_matching')==int(choice['visits'])
            else:
                linked(row,choice,rank,'rank')
                linked(row,choice,binfit,'binned')
                row['shared']=bool(binfit and row['binned_matching']==int(choice['visits']))
            row['two_events']=(int(row['measured'])==2 and row['clock9'] and number(row,'z')>=3.5
                               and number(row,'away')>=2. and number(row,'drop1')>=2.)
            row['double_scale']=(row['two_events'] and row['tail05'] and .33<=number(row,'signed_peak_ratio')<=3.)
            row['double_clean']=(row['double_scale'] and row['sides1'] and row['stable_pair']
                                 and not row['deep_reverse'] and number(row,'separated_z')>=2.)
            yield row


def run(preview,smoke,wd=False):
    prefix='wd_' if wd else 'opportunity_'
    groups=('all','reference')+pop.WD_GROUPS if wd else GROUPS
    extra=('shared','shared_free','two_events','double_scale','double_clean') if wd else EXTRA
    assert smoke or not preview
    root=(OUT/'smoke' if smoke else OUT)/(prefix+'review')
    root.mkdir(exist_ok=True,parents=True)
    pins={}
    data=list(records(preview,pins,wd))
    counts=[]
    for label in groups:
        for sign in ('1','-1'):
            group=[q for q in data if q['sign']==sign and
                   (label=='all' or (label=='reference' and q['control_tic']) or pop.selected(q,label,wd))]
            stats={k:sum(bool(r.get(k)) for r in group) for k in lr.STAGES+extra}
            counts.append(dict(sample=label,sign=sign,stars=len(group),**stats))
    files={}
    for name,items in [(prefix+'review.csv.gz',data),(prefix+'counts.csv',counts)]:
        path=(root if smoke else CAT)/name
        write(path,items)
        files[path.name]=sha(path)
    stats=dict(stars=len(data)//2,available=Counter(r['available'] for r in data),
               positive=next(r for r in counts if r['sign']=='1' and r['sample']=='missing_nss'))
    dump(root/'checks.json',dict(summary=stats,files=files,inputs=pins))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--wd',action='store_true')
    run(**vars(cli.parse_args()))

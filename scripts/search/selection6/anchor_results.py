"""Keep discovery epochs out of a conditional test of the single-pulse sample.

Tabulate the originating event, all other cycles and the subset also
excluding the discovery sector. Drop the contaminated Sector 46 of
the comparison star TIC 63082902. Withheld cycles may have entered
the original selection or share exposure noise. The different clocks
are sensitivity checks on the same star and their scores are dependent.
"""
import argparse
from collections import Counter,defaultdict

import numpy as np
from scripts.search.selection3_review import clean
from . import CAT,OUT,dump,sha
from . import amplitude_tests,local_contrasts
from .census import source
from .catalog import write


def measurements(row,entries,scale,gp):
    usable=[]
    for v in entries:
        if v['selected']!='True' or (row['tic_id']=='63082902' and v['sector']=='46'):
            continue
        assert v['status']=='measured' and int(v['sign'])==1
        z=dict(v,sector=int(v['sector']),cycle=int(v['cycle']))
        if gp:
            z.update(pc4_eps=v['ppm'],pc4_err=v['error_ppm'],pc4_snr=v['snr'])
        usable.append(z)
    assert len({v['cycle'] for v in usable})==len(usable)
    seed=[v for v in usable if v['cycle']==0]
    other=[v for v in usable if v['cycle']!=0]
    different=[v for v in other if v['sector']!=int(row['seed_sector'])]
    assert len(seed)<=1
    def estimate(keep):
        result,_=amplitude_tests.calculate(keep,1. if gp else scale)
        return result
    initial=estimate(seed)
    more=estimate(other)
    outer=estimate(different)
    output=dict(visits=len(entries),seed_measured=bool(seed),epochs=more['available'],**{
                tag+'_'+key:info[key] for tag,info in [('seed',initial),('other',more),('outside',outer)]
                for key in ['available','amplitude','uncertainty','snr','positive','sectors','chi2',
                            'best','peak','floor','drop1','drop2','reduced','max_weight'] if key in info})
    if seed:
        output.update(seed_actual=seed[0]['sector'],seed_masked=seed[0]['masked'])
        for tag,stats in [('other',more),('outside',outer)]:
            if not stats['available']:
                continue
            output[tag+'_expected']=initial['amplitude']/stats['uncertainty']
            output[tag+'_delta']=(stats['amplitude']-initial['amplitude'])/np.hypot(
                                 stats['uncertainty'],initial['uncertainty'])
    if not gp:
        native=[dict(r,pc4_eps=r['native_eps'],pc4_err=r['native_err'],pc4_snr=r['native_snr']) for r in other]
        output['other_native']=estimate(native).get('snr')
    return output


def contrasts(q,rows,label):
    other=[]
    for r in rows:
        if r['selected']!='True' or int(r['cycle'])==0:
            continue
        if q['tic_id']=='63082902' and r['sector']=='46':
            continue
        x=dict(r,cycle=int(r['cycle']))
        x.update({k:float(v) for k,v in r.items() if k.startswith(('pc4_','native_')) and
                  k.endswith(('_err','_ppm','_snr')) and v})
        other.append(x)
    stats=local_contrasts.combine(other)
    assert stats['measured']==len(other)
    return {label+'_'+k:v for k,v in stats.items() if k in ('measured','pc4_lower_snr','pc4_mean_snr',
                'pc4_mean_other','pc4_left_snr','pc4_right_snr','native_lower_snr')}


def evaluate(pins,preview):
    shape=OUT/'smoke/anchor_profiles' if preview else CAT
    red=OUT/'smoke/anchor_red' if preview else CAT
    folder=OUT/'smoke/anchor_clocks' if preview else CAT
    cases={q['test_id']:q for q in source(folder/'anchor_clocks.csv',pins)}
    levels={v['test_id']:float(v['nominal_eps']) for v in source(shape/'anchor_shape_summary.csv.gz',pins)
            if v['mode']=='mask'}
    if not preview:
        assert set(levels)==set(cases)
    visits=defaultdict(list)
    for kind,directory,filename in [('red',red,'red_visits'),('local',shape,'shape_visits'),
                                    ('contrast',shape,'shape_sides')]:
        for v in source(directory/('anchor_'+filename+'.csv.gz'),pins):
            key=v['test_id']
            label=v['mode'] if kind!='red' else 'red'
            visits[key,label].append(v)
    for key,scale in levels.items():
        row=cases[key]
        out=dict(row)
        for label in ('near','far'):
            out.update(contrasts(row,visits.pop((key,label)),label))
        result=[]
        for method in ('original','mask','ramp','red'):
            data=visits.pop((key,method))
            assert any(int(v['cycle'])==0 and int(v['sector'])==int(row['seed_sector']) for v in data)
            r=measurements(row,data,1.e6/scale,method=='red')
            result.append(dict(test_id=key,method=method,tic_id=row['tic_id'],**r))
            for field in ('seed_snr','other_snr','other_drop1','other_native','outside_snr','other_delta',
                          'other_expected','epochs','outside_available','other_peak','other_positive'):
                out[method+'_'+field]=r.get(field)
        assert len({x['visits'] for x in result})==1
        z=[out[k+'_other_snr'] for k in ('mask','ramp','red')]
        out['minimum']=min(z) if None not in z else None
        out['both_sides']=all(out.get(v+'_pc4_lower_snr') is not None and out[v+'_pc4_lower_snr']>=1. for v in ('near','far'))
        out['retest']=out['minimum'] is not None and out['minimum']>=2.
        out['strong_seed']=all(out.get(k+'_seed_snr') is not None and out[k+'_seed_snr']>=3. for k in ('mask','red'))
        yield clean(out),clean(result)
    assert not visits


def run(smoke,preview):
    assert smoke or not preview
    dest=(OUT/'smoke' if smoke else OUT)/'anchor_results'
    dest.mkdir(exist_ok=True,parents=True)
    pins={}
    table=[]
    tests=[]
    for t,values in evaluate(pins,preview):
        table.append(t)
        tests.extend(values)
    assert len(tests)==4*len(table)>0
    files={}
    for label,rows in [('repeats',table),('contrasts',tests)]:
        path=(dest if smoke else CAT)/('anchor_'+label+'.csv.gz')
        write(path,rows)
        files[path.name]=sha(path)
    single=[v for v in table if not v['control_tic']]
    stats=dict(stars=len({v['source_id'] for v in table}),seeds=len({v['seed_id'] for v in table}),
               tests=len(table),methods=len(tests),single_stars=len({v['source_id'] for v in single}),
               selected=Counter(v['label'] for v in single if v['retest']))
    for tag,keep in [('other',lambda v:v['mask_epochs']>0),('outside',lambda v:v['mask_outside_available']>0),
                     ('strong',lambda v:v['strong_seed']),('retest',lambda v:v['retest']),
                     ('both',lambda v:v['retest'] and v['strong_seed']),
                     ('sides',lambda v:v['retest'] and v['strong_seed'] and v['both_sides'])]:
        u=[v for v in single if keep(v)]
        stats[tag+'_seeds']=len({v['seed_id'] for v in u})
        stats[tag+'_stars']=len({v['source_id'] for v in u})
    print(stats,flush=True)
    dump(dest/'checks.json',dict(summary=stats,files=files,inputs=pins))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    run(**vars(cli.parse_args()))

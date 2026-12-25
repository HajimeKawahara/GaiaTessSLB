"""Joint review of selected TESS trials, separated by ephemeris and sign.

Use the exact period, epoch and width to attach an image or orbital check.
Do not borrow a good test from another peak on the same object. Some
ephemerides occur in more than one branch. Keep all test ids and tabulate
distinct ephemerides as well as distinct Gaia ids. The threshold grid is
descriptive. Local scores, overlapping signs and models are correlated.
"""
import argparse
from collections import Counter,defaultdict
import math

from . import CAT,OUT,dump,sha
from .catalog import write
from .census import source

STAGES=('direct','lia','stack')
BANDS=(1.,1.5,2.,2.5,3.)
DELTAS=(4.,9.,16.,25.)
EPHEMERIS=('period_days','center_btjd','duration_days')
GAIA=('status constraint timing_checked transits valid_rv clean_rv mass_scale free_converged '
      'fixed_converged central_converged nested fixed_ordered free_chi2dof free_b fixed_delta '
      'central_delta fixed_b central_mass central_point_ppm central_wd_ppm central_width '
      'strict_delta strict_central strict_converged within_delta within_converged').split()


def exact(row):
    return (row['source_id'],int(row.get('sign',1)),*(float(row[k]) for k in EPHEMERIS))


def index(rows,keys=('test_id',)):
    lookup={}
    for r in rows:
        key=tuple(r[k] for k in keys)
        if len(keys)==1:
            key=key[0]
        assert key not in lookup and key
        lookup[key]=r
    return lookup


def prefixed(q,keys,prefix=''):
    return {prefix+k:q.get(k,'') for k in keys.split()}


def good(r):
    return (r.get('status')=='measured' and r.get('constraint')=='fixed_clock' and
            all(r.get(k)=='True' for k in
                ['timing_checked','nested','fixed_ordered','free_converged','fixed_converged']))


def num(row,k,default=-math.inf):
    field=row.get(k,'')
    return default if field in (None,'') else float(field)


def level(row):
    # All four sides and both estimates of the remaining signal must agree.
    # A high joint score cannot compensate for a failed or missing side.
    x=min(num(row,k) for k in ('drop1','mask_pc4_other','near_pc4_lower_snr','far_pc4_lower_snr'))
    return x if math.isfinite(x) else ''


def criterion(r,z):
    raw=int(r['available'])>=2 and num(r,'snr')>=3. and num(r,'mask_pc4_snr')>=3.
    leave=raw and num(r,'drop1')>=z and num(r,'mask_pc4_other')>=z
    return raw,leave,leave and num(r,'support')>=z


def attach(pins,preview):
    meta={}
    scenes={}
    orbits={}
    matches=defaultdict(list)
    for stage in STAGES[:2]:
        path='direct_clocks.csv' if stage=='direct' else 'lia_follow.csv'
        entries=index(source(CAT/path,pins))
        for k,r in entries.items():
            assert k not in meta
            if stage=='lia':
                assert r['sign']=='rise'
                r['sign']=1
            meta[k]=r
            if stage=='direct':
                matches[exact(r)].append(k)
        folder=OUT/'smoke'/(stage+'_scene') if preview and stage=='direct' else CAT
        filename=('lia_' if stage=='lia' else '')+'scene_models.csv.gz'
        field=index(source(folder/filename,pins),('test_id','model'))
        for (key,m),item in field.items():
            if preview and key not in entries:
                continue
            assert m in ('solo','bright','close') and exact(item)==exact(entries[key])
            scenes[key,m]=item
        label=stage+'_orbits'
        folder=OUT/'smoke'/label if preview else CAT
        orbital=index(source(folder/(label+'.csv'),pins))
        for k,r in orbital.items():
            assert exact(r)==exact(entries[k])
            orbits[k]=r
        if not preview:
            assert set(orbital)==set(entries) and len(field)==len(entries)*3
    for v in source(CAT/'direct_null.csv.gz',pins):
        k=v['source_id']+'_'+v['subset']
        assert k not in meta
        meta[k]=dict(v,period_days=v['period'],center_btjd=v['center'],duration_days=v['width'],
                     sign=1 if v['subset'].startswith('positive') else -1,
                     kind='stack',selection=v['subset'],branch='stack')
    return meta,scenes,orbits,matches


def assemble(pins,preview):
    meta,scenes,orbits,matches=attach(pins,preview)
    coeval=index(source(CAT/'coeval_clocks.csv.gz',pins),('stage','test_id'))
    wanted={x['source_id'] for x in coeval.values()}
    stars=index((v for v in source(CAT/'census.csv.gz',pins) if v['source_id'] in wanted),('source_id',))
    assert set(stars)==wanted
    for stage in STAGES:
        def folder(label):
            return OUT/'smoke'/(stage+'_'+label) if preview and stage!='lia' else CAT
        profiles=index(source(folder('profiles')/(stage+'_shape_summary.csv.gz'),pins),('test_id','mode'))
        seen=set()
        for r in source(folder('red')/(stage+'_red_summary.csv.gz'),pins):
            sid=r['source_id']
            key=r['test_id']
            star=stars[sid]
            assert key not in seen
            seen.add(key)
            q=meta[key]
            co=coeval.pop((stage,key))
            assert r['sign']==co['sign'] and sid==co['source_id'] and exact(q)==exact(r)
            assert all(star[k]==r[k] for k in ['sample','tic_id','new_source','no_nss_solution','control_tic'])
            links=[key] if stage!='stack' else matches.get(exact(r),[])
            # Resolve identical clocks only. Prefer the stack test for a stack.
            parent=min(links,key=lambda t:(meta[t].get('kind')!='stack',t)) if links else ''
            g=orbits.get(parent,{})
            if g:
                assert exact(g)==exact(r)
            if not preview and parent:
                assert g and (parent,'bright') in scenes
            row=dict(stage=stage,**r)
            row.update(prefixed(star,'g_mag flag_bits no_astro_two_body nss_class m2_dark primary_scale '
                                     'previous_selection prior_photometry total_sectors'))
            row.update(prefixed(q,'branch kind selection score clock priority event_id warnings'))
            if stage=='lia':
                row['kind']='lia'
            if stage=='stack':
                row.update(prefixed(q,'draw strength other_snr tail ge trials','stack_'))
            row.update(prefixed(q,'plus_radius plus_relative minus_radius minus_to_plus','discovery_'))
            row.update(prefixed(co,'epochs checked fewer bright dim ensemble_mean ensemble_peak '
                                    'worst_sector worst_cycle','detector_'))
            for mode in ['original','mask','ramp']:
                v=profiles.pop((key,mode))
                assert exact(v)==exact(r)
                row.update(prefixed(v,'measured native_snr native_other pc4_ppm pc4_error pc4_snr pc4_other '
                                      'pc4_positive pc4_chi2',mode+'_'))
                if mode=='mask':
                    for side in ('near','far'):
                        row.update({k:x for k,x in v.items() if k.startswith(side+'_')})
            row.update(link_id=parent,exact_links=' '.join(links))
            for model in ('solo','bright','close'):
                f=scenes.get((parent,model),{})
                if f:
                    assert exact(f)==exact(r)
                row.update(prefixed(f,'measured pc4_snr pc4_other ppm error_ppm nearest leverage chi2dof '
                                      'mean_leak_ppm',model+'_'))
            row.update({k:g.get(k,'') for k in GAIA})
            row['support']=level(row)
            row['joint3'],row['repeat2'],row['sides2']=criterion(row,2.)
            row['comparable']=good(row)
            row['clock9']=row['comparable'] and -1.e-4<=num(row,'fixed_delta')<=9.
            row['central9']=row['clock9'] and row['central_converged']=='True' and -1.e-4<=num(row,'central_delta')<=9.
            row['repeat_clock9']=row['repeat2'] and row['clock9']
            row['sides_clock9']=row['sides2'] and row['clock9']
            row['sides_central9']=row['sides2'] and row['central9']
            yield row
        assert not profiles or preview
    assert not coeval or preview


def counts(items):
    return dict(tests=len(items),clocks=len({exact(k) for k in items}),
                stars=len({k['source_id'] for k in items}),
                controls=len({k['control_tic'] for k in items if k['control_tic']}))


def sensitivity(rows):
    # No orbit rejection for a missing dependency. Report the denominator
    # of usable fixed-clock fits before applying either cost threshold.
    groups={'all':rows,'no_astro':[r for r in rows if r['no_astro_two_body']=='True'],
            'no_nss':[r for r in rows if r['no_nss_solution']=='True'],
            'new':[r for r in rows if r['new_source']=='True'],
            'new_no_nss':[r for r in rows if r['new_source']=='True' and r['no_nss_solution']=='True']}
    for sample,pool in groups.items():
        for stage in ('all',)+STAGES:
            for sign in ('1','-1'):
                selected=[r for r in pool if (stage=='all' or stage==r['stage']) and r['sign']==sign]
                if not selected:
                    continue
                for z in BANDS:
                    parts=[criterion(r,z) for r in selected]
                    joint,repeat,sides=([r for r,p in zip(selected,parts) if p[i]] for i in range(3))
                    timed=[r for r in sides if r['comparable']]
                    for cap in DELTAS:
                        repeat_fit=[r for r in repeat if r['comparable']]
                        repeat_clock=[r for r in repeat_fit if -1.e-4<=num(r,'fixed_delta')<=cap]
                        clock=[r for r in timed if -1.e-4<=num(r,'fixed_delta')<=cap]
                        central=[r for r in clock if r['central_converged']=='True' and
                                 -1.e-4<=num(r,'central_delta')<=cap]
                        out=dict(sample=sample,stage=stage,sign=sign,joint_min=3.,min_z=z,max_delta=cap)
                        for name,items in [('total',selected),('joint',joint),('repeat',repeat),
                                           ('repeat_timed',repeat_fit),('repeat_clock',repeat_clock),
                                           ('sides',sides),('timed',timed),('clock',clock),('central',central)]:
                            out.update({name+'_'+k:v for k,v in counts(items).items()})
                        yield out


def run(smoke,preview):
    assert smoke or not preview
    dest=(OUT/'smoke' if smoke else OUT)/'follow_review'
    dest.mkdir(exist_ok=True,parents=True)
    pins={}
    rows=list(assemble(pins,preview))
    assert len({(r['stage'],r['test_id']) for r in rows})==len(rows)
    sensitivity_rows=list(sensitivity(rows))
    files={}
    for name,table in [('follow_review.csv.gz',rows),('follow_sensitivity.csv',sensitivity_rows)]:
        path=(dest if smoke else CAT)/name
        write(path,table)
        files[name]=sha(path)
    summary=counts(rows)
    summary.update(stages=Counter(r['stage'] for r in rows),lines=len(sensitivity_rows),
                   positive=counts([r for r in rows if r['sign']=='1']),
                   sides=counts([r for r in rows if r['sign']=='1' and r['sides2']]),
                   repeat_fit=counts([r for r in rows if r['sign']=='1' and r['repeat_clock9']]),
                   match=counts([r for r in rows if r['sign']=='1' and r['sides_clock9']]),
                   central=counts([r for r in rows if r['sign']=='1' and r['sides_central9']]))
    print(summary,flush=True)
    dump(dest/'checks.json',dict(inputs=pins,files=files,summary=summary))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    run(**vars(cli.parse_args()))

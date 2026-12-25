"""Review all wider TESS clocks with the survey and image diagnostics.

Keep eclipse sensitivity, motion, localization, orbital phase and scale
as separate tests. A surviving stack is a follow-up flag. Negative tests
are conditional on a positive trigger somewhere on the same star.
"""
import argparse
from collections import defaultdict

from . import OUT,CAT,sha,dump
from . import pair_findings as pair,track_review as tr,wide_motion as wm
from .arc_review import number
from .catalog import write
from .census import source
from .pulse_review import indexed,transfer,ORBIT,PROFILE

FLAGS=pair.FLAGS+('exterior','sensitive','imaged_motion','survives','single_image','single_timed')
BIAS=('measured clipped high low minimum maximum plain_ppm plain_error plain_z plain_away '
      'clipped_ppm clipped_error clipped_z clipped_away clipped_positive clipped_drop1 persistent sensitive').split()
GROUPS=('all','reference','pass','draw','strong','new','previous','no_astrometry','pair','physical')


def flags(r):
    pair.flags(r)
    r['exterior']=r.get('bias_persistent')=='True'
    r['sensitive']=r.get('bias_sensitive')=='True'
    r['imaged_motion']=number(r,'moving_imaged')>0
    r['survives']=r['both'] and r['exterior']
    r['single_image']=(r['kind']=='single' and number(r,'projection_measured')>=1
                       and min(number(r,name) for name in ('projection_z','projection_local_z',
                                                          'deblended_z','bias_clipped_z'))>=3.
                       and r['flanks'] and r['spatial'] and not r['lost'])
    # A single epoch does not determine an independent period. Check
    # the timing constraint stored with the orbital solution explicitly.
    r['single_timed']=(r['single_image'] and r.get('orbit_timing_checked')=='True'
                       and -1.e-4<=number(r,'orbit_fixed_delta')<=9.)


def motions(pins,preview):
    if preview:
        return []
    stars={r['source_id']:r for r in source(CAT/'census.csv.gz',pins)}
    controls={r['source_id']:r for r in source(CAT/'controls.csv',pins)}
    data=list(tr.model('wide',wm.clocks(pins),stars,controls,pins))
    tr.overlap(data)
    return data


def rows(pins,preview,items):
    def read(stage,name):
        if preview:
            path=OUT/'smoke'/stage/name
            if not path.exists():
                return []
        else:
            path=CAT/name
        return source(path,pins)
    panels=list(read('wide_panel','wide_panel.csv'))
    assert panels
    images=indexed(read('wide_profiles','wide_native_profiles.csv.gz'),'test_id mode')
    orbits=indexed(read('wide_orbits','wide_orbits.csv'),'test_id')
    points=indexed(read('wide_location','wide_location_summary.csv.gz'),'test_id mode')
    bias=indexed(read('wide_bias','wide_bias_tests.csv.gz'),'test_id')
    moving=defaultdict(list)
    for v in items:
        moving[v['event_id']].append(v)
    assert set(moving)<={q['test_id'] for q in panels}
    for q in panels:
        r=dict(q)
        k=q['test_id']
        b=bias.get((k,))
        assert b or preview
        if b:
            assert all(q[x]==b[x] for x in ('source_id','sign','period_days','center_btjd','duration_days'))
            assert q['ppm']==b['search_ppm'] and q['n_epochs']==b['epochs']
            transfer(r,b,'bias_',BIAS)
        for m in ('projection','deblended'):
            item=images.get((k,m))
            if item:
                assert item['sign']==q['sign'] and item['period_days']==q['period_days']
                assert abs(float(q['ppm']))==float(item['search_absolute_ppm'])
            assert item or preview
            transfer(r,item,m+'_',[c for c in PROFILE if c!='ratio']+['recovered_ratio','local_masked'])
        g=orbits.get((k,))
        if g:
            assert all(g[x]==q[x] for x in ('period_days','center_btjd','duration_days','cycles','n_epochs'))
        assert g or preview
        transfer(r,g,'orbit_',ORBIT+['mass_scale','free_wd_ppm','central_b','fixed_b','rv_delta'])
        for m,h in [('original','loc_'),('sky','sky_')]:
            transfer(r,points.get((k,m)),h,pair.LOCATION)
        sample=moving[k]
        assert not sample or q['sign']=='1' and q['reference']=='False'
        assert len(sample)<=int(r.get('projection_measured') or 0)
        r['moving_tests']=len(sample)
        if sample:
            for f in tr.LABELS:
                r['moving_'+f]=sum(v[f] for v in sample)
            r['moving_names']=' | '.join(sorted({v['moving_name'] for v in sample if v.get('moving_name')}))
        flags(r)
        yield r


def subsets(r):
    if r['reference']=='True':
        return {'reference'}
    sets={'all','new' if r['new_source']=='True' else 'previous',*r['selection'].split()}
    if r['no_astro_two_body']=='True':
        sets.add('no_astrometry')
    if 'pair' in r['methods'].split():
        sets.add('pair')
    if set(r['methods'].split())-{'pair'}:
        sets.add('physical')
    return sets


def recount(records):
    for label in GROUPS:
        for sign in ('1','-1'):
            group=[r for r in records if r['sign']==sign and label in subsets(r)]
            result=dict(group=label,sign=sign,tests=len(group),stars=len({v['source_id'] for v in group}))
            for key in FLAGS:
                passed=[q for q in group if q[key]]
                result[key]=len(passed)
                result[key+'_stars']=len({v['source_id'] for v in passed})
            yield result


def run(smoke,preview):
    assert smoke or not preview
    pins={}
    root=(OUT/'smoke' if smoke else OUT)/'wide_findings'
    root.mkdir(parents=True,exist_ok=True)
    tracks=motions(pins,preview)
    data=list(rows(pins,preview,tracks))
    counts=list(recount(data))
    files={}
    for name,table in [('wide_findings.csv',data),('wide_outcomes.csv',counts),('wide_motion.csv.gz',tracks)]:
        path=(root if smoke else CAT)/name
        write(path,table)
        files[path.name]=sha(path)
    stats=dict(clocks=len(data),stars=len({r['source_id'] for r in data}),
               image=sum('projection_measured' in r for r in data),
               orbits=sum('orbit_status' in r for r in data),moving=len(tracks),
               overlaps=len({r['group'] for r in tracks}),counts=counts)
    dump(root/'checks.json',dict(summary=stats,inputs=pins,files=files))
    print({k:v for k,v in stats.items() if k!='counts'},flush=True)
    print('Group Sign Stars',' '.join(FLAGS),flush=True)
    for v in counts:
        print(v['group'],v['sign'],v['stars'],*(v[k+'_stars'] for k in FLAGS),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    run(**vars(cli.parse_args()))

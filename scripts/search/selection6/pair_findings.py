"""Check which free-phase clocks survive independent timing and image tests.

Leave the original direction and exact score of every test available.
A central chord is a physical scale check at a fixed period and phase.
Each screen is conditional on prior target and clock selection.
"""
import argparse
from collections import defaultdict

from . import OUT,CAT,sha,dump
from .arc_review import number
from .catalog import write
from .census import source
from .pulse_review import indexed,transfer,ORBIT,PROFILE


FLAGS=('image','red','flanks','deblended','persistent','timed','central','checked','consistent',
       'spatial','crossing','lost','localized','scale','wd','point','scaled','both')
LOCATION='trials n ppm error z best_z east north radius edge fit_r90 fit_ge search_r90'.split()


def flags(r):
    v=lambda k:number(r,k)
    def repeat(prefix):
        n=v(prefix+'measured')
        return (n>=2 and v(prefix+'positive')>=max(2,.6*n) and v(prefix+'z')>=3 and
                v(prefix+'drop1')>=2 and v(prefix+'away')>=2)
    r['image']=repeat('projection_')
    r['red']=repeat('projection_local_')
    r['flanks']=min(v('projection_local_'+name+'_pc4_lower_snr') for name in ('near','far'))>=1.
    r['deblended']=repeat('deblended_')
    r['persistent']=r['image'] and r['red'] and r['flanks']
    r['checked']=r.get('orbit_constraint')=='fixed_clock' and r.get('orbit_timing_checked')=='True'
    r['timed']=r['checked'] and -1.e-4<=v('orbit_fixed_delta')<=9.
    r['central']=r['timed'] and -1.e-4<=v('orbit_central_delta')<=9.
    r['consistent']=r['persistent'] and r['timed']
    r['spatial']=(v('loc_z')>=3. and v('loc_radius')<=v('loc_fit_r90') and r.get('loc_edge')=='False')
    r['crossing']=v('moving_near')>=1
    r['lost']=v('moving_attenuated')>=1
    r['localized']=r['consistent'] and r['spatial'] and not r['lost']
    # Trial heights use the signed-stack direction. The dip analysis
    # applies the identical absolute lens scale as a sign comparison.
    w=v('orbit_central_width')
    m=v('orbit_central_mass')
    h=int(r['sign'])*v('projection_ppm') if r.get('projection_ppm') else 0.
    support=[]
    for name,low,high in [('wd',.3,1.4),('point',1.2,100.)]:
        a=v('orbit_central_'+name+'_ppm')
        if a>0:
            r[name+'_ratio']=h/a
        r[name]=(a>0 and .33<=h/a<=3. and low<=m<=high and .5<=w/v('duration_days')<=2.)
        if r[name]:
            support.append(name)
    r['scale']=bool(support)
    r['scaled']=r['consistent'] and r['central'] and r['scale']
    r['both']=r['scaled'] and r['localized'] and r['deblended']


def rows(pins,preview):
    def read(file):
        if preview and not (CAT/file).exists():
            return []
        return source(CAT/file,pins)
    panels=list(source(CAT/'pair_panel.csv',pins))
    images=indexed(read('pair_profiles.csv.gz'),'test_id mode')
    orbits=indexed(read('pair_orbits.csv'),'test_id')
    points=indexed(read('pair_location_summary.csv.gz'),'test_id mode')
    moving=defaultdict(list)
    for v in read('track_review.csv.gz'):
        if v['sample_test']=='paired':
            moving[v['event_id']].append(v)
    for q in panels:
        r=dict(q)
        k=q['test_id']
        for mode in ('projection','deblended'):
            item=images.get((k,mode))
            if item:
                assert item['sign']==q['sign'] and item['period_days']==q['period_days']
                assert abs(float(q['ppm']))==float(item['search_absolute_ppm'])
            names=[c for c in PROFILE if c!='ratio']+['recovered_ratio','local_masked']
            transfer(r,item,mode+'_',names)
            assert item or preview
        g=orbits.get((k,))
        if g:
            assert all(g[x]==q[x] for x in ('period_days','center_btjd','duration_days','cycles','n_epochs'))
        assert g or preview
        transfer(r,g,'orbit_',ORBIT+['mass_scale','free_wd_ppm','central_b','fixed_b','rv_delta'])
        for m,h in [('original','loc_'),('sky','sky_')]:
            transfer(r,points.get((k,m)),h,LOCATION)
        tests=moving[k]
        expected=q['primary']=='True' and q['sign']=='1' and q['reference']=='False'
        if not preview and expected:
            assert len(tests)==int(r['projection_measured'])
        assert not tests or expected
        r['moving_tests']=len(tests)
        if tests:
            for f in ('near','directed','attenuated','persists'):
                r['moving_'+f]=sum(v[f]=='True' for v in tests)
            r['moving_names']=' | '.join(sorted({v['moving_name'] for v in tests if v.get('moving_name')}))
        flags(r)
        yield r


def recount(records):
    for label in ('all','reference','strict','draw','strong'):
        for sign in ('1','-1'):
            def use(r):
                if r['reference']=='True':
                    return label=='reference'
                return label=='all' or label in r['selection'].split()
            group=[r for r in records if r['sign']==sign and use(r) and r['primary']=='True']
            result=dict(group=label,sign=sign,tests=len(group),stars=len({v['source_id'] for v in group}))
            for key in FLAGS:
                passed=[q for q in group if q[key]]
                result[key]=len(passed)
                result[key+'_stars']=len({v['source_id'] for v in passed})
            yield result


def run(smoke,preview):
    assert smoke or not preview
    pins={}
    root=(OUT/'smoke' if smoke else OUT)/'pair_findings'
    root.mkdir(parents=True,exist_ok=True)
    data=list(rows(pins,preview))
    counts=list(recount(data))
    files={}
    for name,table in [('pair_findings.csv',data),('pair_outcomes.csv',counts)]:
        path=(root if smoke else CAT)/name
        write(path,table)
        files[path.name]=sha(path)
    stats=dict(clocks=len(data),stars=len({r['source_id'] for r in data}),
               image=sum('projection_measured' in r for r in data),
               orbits=sum('orbit_status' in r for r in data),moving=sum(r['moving_tests'] for r in data),
               selected=sum(q['primary']=='True' for q in data),counts=counts)
    dump(root/'checks.json',dict(summary=stats,inputs=pins,files=files))
    print({k:v for k,v in stats.items() if k!='counts'},flush=True)
    for v in counts:
        print(v['group'],v['sign'],v['stars'],*(v[k+'_stars'] for k in FLAGS),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    run(**vars(cli.parse_args()))

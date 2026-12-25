"""Conditional TESS and geocentric windows for TIC 274625582.

Keep the old forecast intact. Carry each timing alternative,
including the dimming in the image search, to 2027 and the planned part
of 2028. A label groups the alternatives for one particular revolution.
Within-season and between-model ranges are not timing confidence intervals.
The clock and sector recommendations do not include spacecraft gaps.
"""
import argparse
from datetime import datetime,timezone,timedelta
import math
from astropy.coordinates import SkyCoord

from . import CAT,OUT,dump,load,sha,pointing
from . import lead_folds
from .lead_map import SID,TIC
from .catalog import write
from .census import source
from .epoch_checks import pin

JST=timezone(timedelta(hours=9))


def plans(preview,pins):
    def table(stage,file):
        return source((OUT/'smoke'/stage if preview else CAT)/file,pins)
    ref=next(r for r in table('rank_orbits','rank_orbits.csv') if r['source_id']==SID and r['sign']=='1')
    context=lead_folds.clocks(preview,pins,ref)
    phases=[]
    for name in ('rank','shorter','center_gaia','fit_gaia','bls','shared','opposite'):
        c,p,w=context[20][1][name]
        phases.append((name,c,p,w,0 if name=='opposite' else 1))
    for i in range(1,5):
        samples={(z['held'],z['image_held']) for s,z in context.values() if s==i}
        assert len(samples)==1
        a,b=samples.pop()
        phases.extend([(f'held_{i}',*a,1),(f'images_{i}',*b,1)])
    for r in table('arc_scan','arc_clocks.csv'):
        if r['source_id']==SID:
            name='image_rise' if r['sign']=='1' else 'image_dip'
            phases.append((name,float(r['center_btjd']),float(r['period_days']),float(r['duration_days']),int(r['sign'])))
    assert len(phases)==17
    def add(name,r):
        ep,p,w=[float(r[k]) for k in ('center_btjd','period_days','duration_days')]
        phases.append((name,ep,p,w,int(r['sign'])))
    for r in table('lens_search','lens_fits.csv.gz'):
        if r['source_id']==SID and r['rule']=='repeat':
            add('lens' if r['sign']=='1' else 'lens_dip',r)
    for r in table('lead_grid','lead_grid_choices.csv.gz'):
        if r['method']=='union' and r['held']=='all':
            add('dense' if r['sign']=='1' else 'dense_dip',r)
        elif r['method']=='union' and r['sign']=='1':
            add('omit_'+r['test_id'].split('.')[-1],r)
        elif r['method'] in ('disk A','disk B') and r['sign']=='1' and r['held']=='all':
            add(r['method'].replace(' ','_'),r)
    assert len(phases)==len(set(a[0] for a in phases))==26
    return phases


def geotime(when,coord):
    utc,dt=pointing.geocentric(when,coord)
    stamp=datetime.fromisoformat(utc).replace(tzinfo=timezone.utc)
    return stamp.isoformat(timespec='seconds'),stamp.astimezone(JST).isoformat(timespec='seconds'),dt


def future(preview,pins):
    target=OUT/'targets'/(SID+'.json')
    for f in [target,pointing.PLACE/'sector.html',pointing.PLACE/'reader/tess_stars2px.py']:
        pin(pins,f)
    obj=load(target)['match']
    model,hits=pointing.projections(obj)
    sectors=pointing.program(model)
    coord=SkyCoord(float(obj['ra']),float(obj['dec']),unit='deg')
    clocks=plans(preview,pins)
    legacy={(int(v['cycle']),v['clock']):v for v in source(CAT/'planned_sectors.csv',pins)
            if v['source_id']==SID}
    rank,tc,p,w,sign=clocks[0]
    assert rank=='rank' and sign==1
    for cycle in sorted(i for i,code in legacy if code=='gaia'):
        base=legacy[cycle,'gaia']
        gaia=float(base['btjd'])
        picked=tc+p*round((gaia-tc)/p)
        for code,c,period,width,sign in clocks:
            n=round((picked-c)/period)
            if code=='opposite':
                n=math.ceil((picked-c)/period)
            value=c+n*period
            utc,jst,correction=geotime(value,coord)
            before,begin,_=geotime(value-width/2.,coord)
            after,end,_=geotime(value+width/2.,coord)
            matches=[i for i,r in sectors.items() if r['start']<=utc[:10]<r['stop']]
            if not matches:
                assert code=='opposite' and utc[:10]>=sectors[134]['stop']
                continue
            s,=matches
            projected=hits.get((s,False),(None,)*4)
            aberrated=hits.get((s,True),(None,)*4)
            day=datetime.fromisoformat(utc).replace(tzinfo=None)
            margin=min(abs((day-datetime.fromisoformat(sectors[s][k])).total_seconds()/86400.)
                       for k in ('start','stop'))
            if code in ('bls','shared'):
                assert abs(value-float(legacy[cycle,code]['btjd']))<1.e-7
            # The independent image re-fit of the free Gaia solution can be
            # numerically distinct from the older free fit.
            if code=='fit_gaia':
                assert abs(value-gaia)<.0005
            yield dict(source_id=SID,tic_id=TIC,label_cycle=cycle,clock=code,sign=sign,clock_cycle=n,
                       period_days=period,t0_btjd=c,btjd=value,width_days=width,width_hours=24.*width,
                       from_rank_hours=(value-picked)*24.,old_gaia_btjd=gaia,
                       old_gaia_local_sigma_days=base['gaia_local_sigma_days'],
                       light_days=correction,utc_geocenter=utc,jst_geocenter=jst,start_utc=before,
                       end_utc=after,start_jst=begin,end_jst=end,sector=s,
                       sector_start=sectors[s]['start'],sector_stop=sectors[s]['stop'],
                       days_to_boundary=margin,near_boundary=margin<2.,planned_detector=bool(projected[0]),
                       cam=projected[0],ccd=projected[1],column=projected[2],row=projected[3],
                       aberrated=bool(aberrated[0]),aberrated_cam=aberrated[0],aberrated_ccd=aberrated[1])


def summarize(windows):
    groups={}
    for q in windows:
        a=groups.setdefault(q['label_cycle'],{})
        assert q['clock'] not in a
        a[q['clock']]=q
    for n,items in sorted(groups.items()):
        rise=items['rank']
        dip=items['image_dip']
        test=items['image_rise']
        nearby=[items[name]['from_rank_hours'] for name in ('rank','bls','shared','image_rise')]
        forecasts=[v['from_rank_hours'] for label,v in items.items() if label.startswith(('held_','images_'))]
        assert len(forecasts)==8
        lens=items['lens']
        peak=items['dense']
        ensemble=[items[k] for k in ('rank','lens','dense','disk_A','disk_B','omit_1','omit_2','omit_3')]
        # Span over eight timing choices. This is not a posterior interval.
        assert all(x['sign']==1 for x in ensemble)
        yield dict(tic_id=TIC,source_id=SID,label_cycle=n,sector=rise['sector'],
                   dense_utc=peak['utc_geocenter'],dense_jst=peak['jst_geocenter'],dense_btjd=peak['btjd'],
                   dense_sector=peak['sector'],dense_detector=peak['planned_detector'],
                   dense_boundary_days=peak['days_to_boundary'],dense_shift_hours=peak['from_rank_hours'],
                   dense_start_jst=peak['start_jst'],dense_end_jst=peak['end_jst'],
                   lens_jst=lens['jst_geocenter'],lens_shift_hours=lens['from_rank_hours'],
                   first_center_jst=min(q['jst_geocenter'] for q in ensemble),
                   last_center_jst=max(q['jst_geocenter'] for q in ensemble),
                   span_start_jst=min(q['start_jst'] for q in ensemble),
                   span_end_jst=max(q['end_jst'] for q in ensemble),
                   span_start_utc=min(q['start_utc'] for q in ensemble),
                   span_end_utc=max(q['end_utc'] for q in ensemble),
                   models_on_detector=sum(q['planned_detector'] for q in ensemble),
                   models_at_boundary=sum(q['near_boundary'] for q in ensemble),
                   dense_dip_jst=items['dense_dip']['jst_geocenter'],
                   on_detector=rise['planned_detector'],boundary_days=rise['days_to_boundary'],
                   rise_utc=rise['utc_geocenter'],rise_jst=rise['jst_geocenter'],
                   rise_btjd=rise['btjd'],rise_start_jst=rise['start_jst'],rise_end_jst=rise['end_jst'],
                   image_shift_hours=test['from_rank_hours'],gaia_shift_hours=items['fit_gaia']['from_rank_hours'],
                   other_min_hours=min(nearby),other_max_hours=max(nearby),held_min_hours=min(forecasts),
                   held_max_hours=max(forecasts),dip_utc=dip['utc_geocenter'],dip_jst=dip['jst_geocenter'],
                   dip_btjd=dip['btjd'],dip_sector=dip['sector'],dip_detector=dip['planned_detector'],
                   dip_shift_hours=dip['from_rank_hours'])


def run(smoke,preview):
    assert smoke or not preview
    dest=(OUT/'smoke' if smoke else OUT)/'lead_windows'
    dest.mkdir(exist_ok=True,parents=True)
    pins={}
    windows=list(future(preview,pins))
    rows=list(summarize(windows))
    files={}
    for name,items in [('windows',rows),('alternatives',windows)]:
        path=(dest if smoke else CAT)/('lead_'+name+'.csv')
        write(path,items)
        files[path.name]=sha(path)
    stats=dict(cycles=len(rows),alternatives=len(windows),
               dense_field=sum(r['dense_detector'] for r in rows),all_eight=sum(r['models_on_detector']==8 for r in rows),
               in_field=sum(r['on_detector'] for r in rows),dip_field=sum(r['dip_detector'] for r in rows),
               together=sum(r['on_detector'] and r['dip_detector'] for r in rows))
    dump(dest/'checks.json',dict(inputs=pins,summary=stats,files=files))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    run(**vars(cli.parse_args()))

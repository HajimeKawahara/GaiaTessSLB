"""Prospective TESS coverage of positive clocks on stars with no NSS solution.

Use every sampled positive reading choice, physically scaled repeat and
two-visit checks, and positive triggers from withheld TESS seasons. The selection here does
not confirm or rank candidates. Keep rejected clocks as negative examples
for future testing. Predictions are conditional on the nominal TESS clock,
held fixed. Contact times contain no period uncertainty or spacecraft gaps.
"""
import argparse
from collections import defaultdict
from datetime import datetime
import math

from astropy.coordinates import SkyCoord
from astropy.time import Time

from . import CAT,OUT,sha,dump,pointing,lead_windows
from .catalog import write
from .census import source
from .epoch_checks import pin


def clocks(preview,pins):
    """Index unique ephemerides by the actual time, period and width."""
    held={q['test_id'] for q in source(CAT/'held_location_clocks.csv.gz',pins)
          if 'forecast' in q['selection'].split() and q['sign']=='1'}
    for name in ('pulse_review','opportunity_review','wd_review'):
        base=OUT/'smoke'/name if preview else CAT
        for r in source(base/(name+'.csv.gz'),pins):
            if r['control_tic'] or r['sign']!='1':
                continue
            if name=='pulse_review':
                if r['primary']!='True':
                    continue
                reason='sampled'
                prefix='projection_'
                method=r['grid']
                cost=r.get('orbit_fixed_delta')
            else:
                if r['available']!='True':
                    continue
                if r['forecast']=='True':
                    reason='forecast'
                elif r['double_clean']=='True':
                    reason='two visits'
                elif r['scaled']=='True':
                    reason='scale screen'
                elif r['double_scale']=='True':
                    reason='two scale screen'
                elif r['test_id'] in held:
                    reason='withheld seasons'
                else:
                    continue
                prefix=''
                method=name.split('_')[0]
                cost=r.get('fixed_delta')
            assert r['no_nss_solution']=='True'
            item={k:r[k] for k in ('source_id','tic_id','test_id','period_days','center_btjd',
                                    'duration_days','model','expected')}
            item.update(origin=name,reason=reason,search=method,fixed_delta=cost)
            for k in ['measured','positive','ppm','error','z','drop1','away']:
                item['image_'+k]=r.get(prefix+k,'')
            if prefix:
                for k in ['clock9','scaled','stable_separated','stable_location','motion_hit','motion_loss']:
                    item[k]=r.get(k,'')
                for k in ['repeat','free','all']:
                    for suffix in ['tail','family_tail']:
                        item[k+'_'+suffix]=r.get(k+'_'+suffix,'')
            else:
                item.update(clock9=r['clock9'],scaled=r['scaled'],repeat_tail=r['tail'],
                            forecast=r['forecast'],double_clean=r['double_clean'],
                            double_scale=r['double_scale'],season_trigger=r['test_id'] in held,
                            repeat_family_tail=r['repeat_group_tail'],prediction_tail=r['forecast_tail'],
                            prediction_family_tail=r['forecast_group_tail'])
            yield item


def events(c,position,coord,sectors,hits):
    begin=sectors[112]['start']
    end=sectors[134]['stop']
    p,t,w=[float(c[k]) for k in ('period_days','center_btjd','duration_days')]
    first=math.floor((Time(begin,scale='utc').tdb.jd-2457000.-t)/p)-1
    last=math.ceil((Time(end,scale='utc').tdb.jd-2457000.-t)/p)+1
    for n in range(first,last+1):
        when=t+n*p
        utc,jst,light=lead_windows.geotime(when,coord)
        if not (begin<=utc[:10]<end):
            continue
        b,local_start,_=lead_windows.geotime(when-w*.5,coord)
        e,local_end,_=lead_windows.geotime(when+w*.5,coord)
        s,=[k for k,v in sectors.items() if v['start']<=utc[:10]<v['stop']]
        sec=sectors[s]
        center=datetime.fromisoformat(utc).replace(tzinfo=None)
        delta=min(abs((center-datetime.fromisoformat(sec[k])).total_seconds()/86400.) for k in ('start','stop'))
        predicted=hits.get((s,False),(None,)*4)
        aberrated=hits.get((s,True),(None,)*4)
        record={k:c[k] for k in ('source_id','tic_id','clock','period_days','duration_days','center_btjd')}
        record.update(position,cycle=n,btjd=when,light_days=light,start_utc=b,utc_geocenter=utc,end_utc=e,
                      start_jst=local_start,jst_geocenter=jst,end_jst=local_end,sector=s,
                      sector_start=sec['start'],sector_stop=sec['stop'],days_to_boundary=delta,
                      planned_detector=bool(predicted[0]),camera=predicted[0],ccd=predicted[1],
                      column=predicted[2],row=predicted[3],aberrated=bool(aberrated[0]),
                      aberrated_camera=aberrated[0],aberrated_ccd=aberrated[1],
                      aberrated_column=aberrated[2],aberrated_row=aberrated[3])
        def edge(hit):
            x,y=hit[2:]
            return min(x-44.5,2092.5-x,y-.5,2048.5-y)
        if predicted[0] and predicted[:2]==aberrated[:2]:
            record['edge_pixels']=min(edge(predicted),edge(aberrated))
        record['interior']=(record.get('edge_pixels',-1.)>=4.5 and delta>=2.+w/2.)
        yield record


def run(smoke,preview):
    assert smoke or not preview
    dest=(OUT/'smoke' if smoke else OUT)/'pulse_calendar'
    dest.mkdir(parents=True,exist_ok=True)
    pins={}
    for name in ['sector.html','reader/tess_stars2px.py','checks.json']:
        pin(pins,pointing.PLACE/name)
    links=list(clocks(preview,pins))
    assert sum(q['reason']=='sampled' for q in links)==25
    assert len(links)==len({(q['origin'],q['test_id']) for q in links})
    groups=defaultdict(dict)
    for r in links:
        sid=r['source_id']
        k=tuple(float(r[c]) for c in ('period_days','center_btjd','duration_days'))
        groups[sid].setdefault(k,[]).append(r)
    stars={r['source_id']:r for r in source(CAT/'census.csv.gz',pins) if r['source_id'] in groups}
    assert groups.keys()==stars.keys()
    windows=[]
    table=[]
    layout=None
    for sid,lookup in sorted(groups.items()):
        star=stars[sid]
        model,hits=pointing.projections(star)
        if layout is None:
            layout=pointing.program(model)
        coord=SkyCoord(float(star['ra']),float(star['dec']),unit='deg')
        position={k:star[k] for k in ('ra','dec','g_mag','flag_bits','no_nss_solution')}
        for j,((period,t,width),rows) in enumerate(sorted(lookup.items()),1):
            code=sid+'.candidate.'+str(j)
            for v in rows:
                v['clock']=code
                assert v['tic_id']==star['tic_id']
            c=dict(source_id=sid,tic_id=star['tic_id'],**position,clock=code,links=len(rows),
                   searches=' '.join(v['search'] for v in rows),tests=' '.join(v['test_id'] for v in rows),
                   period_days=period,center_btjd=t,duration_days=width)
            series=list(events(c,position,coord,layout,hits))
            windows.extend(series)
            c['cycles']=len(series)
            for category in ['planned_detector','interior']:
                relevant=[v for v in series if v[category]]
                c[category]=len(relevant)
                if relevant:
                    v=relevant[0]
                    c[category+'_first_jst']=v['jst_geocenter']
                    c[category+'_sector']=v['sector']
            table.append(c)
    # Group intersecting contact intervals across ephemerides per star.
    high={}
    counter=defaultdict(int)
    for r in sorted(windows,key=lambda q:q['btjd']-.5*q['duration_days']):
        sid=r['source_id']
        if r['btjd']-.5*r['duration_days']>high.get(sid,-math.inf):
            counter[sid]+=1
        high[sid]=max(high.get(sid,-math.inf),r['btjd']+.5*r['duration_days'])
        r['window_group']=sid+'.'+str(counter[sid])
    windows.sort(key=lambda r:r['btjd'])
    files={}
    for label,rows in [('sources',table),('links',links),('windows',windows)]:
        name='pulse_calendar_'+label+'.csv'
        path=(dest if smoke else CAT)/name
        write(path,rows)
        files[name]=sha(path)
    stats=dict(stars=len(stars),links=len(links),clocks=len(table),centers=len(windows),
               projected=sum(r['planned_detector'] for r in windows),interior=sum(r['interior'] for r in windows),
               groups=sum(counter.values()),planned_groups=len({r['window_group'] for r in windows if r['planned_detector']}),
               interior_groups=len({r['window_group'] for r in windows if r['interior']}),
               in_field=len({r['source_id'] for r in windows if r['planned_detector']}),
               usable_geometry=len({r['source_id'] for r in windows if r['interior']}))
    dump(dest/'checks.json',dict(inputs=pins,summary=stats,files=files,layout=layout))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    run(**vars(cli.parse_args()))

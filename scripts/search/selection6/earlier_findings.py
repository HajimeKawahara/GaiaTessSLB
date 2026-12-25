"""Separate tentative signals, coverage gaps and recurrent archive clocks.

A signed peak in a pipeline curve and its original aperture uses the
same exposures. Even the two-mission search selects on both data sets.
Record the independent fixed-clock transfers in separate columns.
"""
import argparse
from collections import defaultdict

from . import CAT,OUT,dump,sha
from . import kepler_light as kl
from .pulse_review import indexed,transfer,ORBIT
from .arc_review import number
from .catalog import write
from .census import source


COLUMNS=('status attempts measured masked amplitude error z positive nsectors drop1 away chi2 '
         'near_adjusted_lower_snr far_adjusted_lower_snr near_native_lower_snr far_native_lower_snr '
         'extra_measured extra_masked extra_amplitude extra_error extra_z extra_positive').split()
PROBE='status measured ppm error z local_snr local_remote_snr tail all_tail repeat'.split()
LABELS=('one','single_both','recurrent','shape','sap','both','transferred_clock','tested',
        'time','central','consistent','proportional','wd','point','weak_single','centroid_flag')


def flags(r):
    def v(k):
        return number(r,k)
    def repeat(m):
        n=v(m+'measured')
        return n>=2 and v(m+'positive')>=max(2,.6*n) and v(m+'z')>=3 and v(m+'drop1')>=2
    def sides(m):
        return min(v(m+k+'_adjusted_lower_snr') for k in ('near','far'))>=1.
    r['one']=r['kind']=='single' and v('pdc_seed_snr')>=3.
    r['single_both']=r['one'] and v('sap_seed_snr')>=3.
    r['recurrent']=repeat('pdc_')
    r['shape']=r['recurrent'] and sides('pdc_')
    r['sap']=repeat('sap_') and sides('sap_')
    r['both']=r['shape'] and r['sap']
    r['transferred_clock']=(r.get('test_tess_repeat')=='True' or
                           all(r.get('test_'+k+'_repeat')=='True' for k in ('pdc','sap')))
    r['tested']=r.get('orbit_timing_checked')=='True'
    r['time']=r['tested'] and -1.e-4<=v('orbit_fixed_delta')<=9.
    r['central']=r['time'] and -1.e-4<=v('orbit_central_delta')<=9.
    r['centroid_flag']=v('large_shift')>=1
    r['consistent']=r['both'] and r['time'] and r.get('orbit_constraint')=='fixed_clock'
    r['weak_single']=r['single_both'] and r['time']
    mass=v('orbit_central_mass')
    width=v('orbit_central_width')/v('duration_days')
    observed=v('pdc_seed_eps' if r['kind']=='single' else 'pdc_amplitude')
    for model,lo,hi in [('wd',.3,1.4),('point',1.2,100.)]:
        expected=v('orbit_central_'+model+'_ppm')
        r[model]=bool(.5<=width<=2. and lo<=mass<=hi and expected>0 and .33<=observed/expected<=3.)
    r['proportional']=r['consistent'] and r['central'] and (r['wd'] or r['point'])


def read(pins,preview):
    def group(stage,part):
        return source(kl.table(stage,preview)/part,pins)
    fits={} if preview else indexed(group('earlier_orbits','earlier_orbits.csv'),'test_id')
    native=indexed(group('earlier_native','earlier_profiles.csv.gz'),'test_id mode')
    local=indexed(group('earlier_native','earlier_local.csv.gz'),'test_id mode cycle')
    epochs=defaultdict(list)
    for q in group('earlier_native','earlier_epochs.csv.gz'):
        epochs[q['test_id']].append(q)
    test=indexed(group('mission_transfer','mission_clocks.csv.gz'),'test_id band')
    for q in group('earlier_panel','earlier_panel.csv'):
        k=q['test_id']
        r=dict(q)
        for m in ('pdc','sap'):
            profile=native[k,m]
            transfer(r,profile,m+'_',COLUMNS)
            if q['kind']=='single':
                core=local.get((k,m,'0'))
                if core:
                    assert core['sector']==q['seed_section']
                    close=float(core['center_btjd'])-float(q['center_btjd'])
                    assert abs(close)<1.e-8
                    transfer(r,core,m+'_seed_','status eps uncertainty snr depth_snr masked'.split())
        for band in ('pdc','sap','tess'):
            value=test.get((k,band))
            if value:
                assert value['source_id']==q['source_id']
                assert float(value['period_days'])==float(q['period_days'])
                # Single-event forecasts used the time of the nearest draw.
                delta=float(value['center_btjd'])-float(q['center_btjd'])
                assert abs(delta-float(q['grid_epoch_offset'] or 0.))<1.e-8
                transfer(r,value,'test_'+band+'_',PROBE)
        if not preview:
            fit=fits[k,]
            assert all(q[c]==fit[c] for c in ('period_days','center_btjd','cycles','duration_days','sign'))
            transfer(r,fit,'orbit_',ORBIT+['mass_scale','rv_delta'])
        valid=[v for v in epochs[k] if v['centroid_status']=='measured']
        r.update(centroids=len(valid),large_shift=sum(float(v['centroid_tail'])<=.01 for v in valid))
        if valid:
            high=max(valid,key=lambda v:float(v['centroid_scaled']))
            r.update(centroid_sector=high['sector'],centroid_cycle=high['cycle'],
                     centroid_pixels=high['centroid_distance'],centroid_tail=high['centroid_tail'])
        flags(r)
        yield r


def count(records):
    for label in ('all','new_source','no_nss_solution','reference'):
        for kind in ('all','single','orbit','kepler','joint','archive'):
            for sign in ('1','-1'):
                def keep(r):
                    if sign!=r['sign'] or (kind!='all' and kind!=r['kind']):
                        return False
                    if r['reference']=='True':
                        return label=='reference'
                    return label=='all' or label!='reference' and r[label]=='True'
                subset=[r for r in records if keep(r)]
                row=dict(group=label,kind=kind,sign=sign,clocks=len(subset),
                         stars=len({r['source_id'] for r in subset}))
                for key in LABELS:
                    use=[r for r in subset if r[key]]
                    row[key]=len(use)
                    row[key+'_stars']=len({r['source_id'] for r in use})
                yield row


def run(smoke,preview):
    assert smoke or not preview
    pins={}
    root=kl.archive('earlier_findings',smoke)
    root.mkdir(exist_ok=True,parents=True)
    data=list(read(pins,preview))
    totals=list(count(data))
    files={}
    for name,rows in [('findings',data),('counts',totals)]:
        f=(root if smoke else CAT)/('earlier_'+name+'.csv')
        write(f,rows)
        files[f.name]=sha(f)
    stats=dict(stars=len({r['source_id'] for r in data}),tests=len(data),margins=totals)
    dump(root/'checks.json',dict(summary=stats,inputs=pins,files=files))
    print('Tests',len(data),'Stars',stats['stars'],*LABELS)
    for q in totals:
        if q['kind']=='all':
            print(q['group'],q['sign'],q['stars'],*(q[k+'_stars'] for k in LABELS),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    run(**vars(cli.parse_args()))

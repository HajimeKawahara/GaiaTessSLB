"""Choose direct-image and polarity retest clocks for Gaia time-series fits.

This is an inclusive follow-up list. Local scores from the same exposures
are dependent. A large score here never implies a discovery.
"""
import argparse
from collections import Counter, defaultdict

from . import CAT, OUT, dump, sha
from .catalog import write
from .census import source


def value(item,k,default=-1.e9):
    return float(item[k]) if item.get(k) else default


def reasons(r):
    priority=r['priority']
    single=r['kind'] in ('single','weak')
    if r['control_tic']:
        return ['reference'] if not single else []
    result=[]
    if priority in ('review','caution','inspect','weak','comparison'):
        result.append('priority')
    if single:
        if value(r,'supported',0)>0:
            result.append('recurrence')
        if value(r,'pc4_snr')>=5 and value(r,'near_lower_snr')>=2:
            if r['same_draw_scale']=='True':
                result.append('pulse scale')
            elif r['no_nss_solution']=='True' and value(r,'plus_radius',1000)<=16:
                upper=value(r,'point_q995_ppm')
                if upper>0 and 0<value(r,'pc4_ppm')<=3*upper:
                    result.append('near target')
    else:
        if value(r,'pc4_snr')>4 and value(r,'pc4_other')>1.5:
            result.append('local image')
        for loc in ('near','far'):
            if value(r,loc+'_other')>=2 and value(r,loc+'_lower_snr')>=2:
                result.append(loc+' sides')
        if r['same_draw_scale']=='True' and value(r,'survey_snr')>=4 and value(r,'survey_other')>=2:
            result.append('pulse scale')
    return result


def collate(branch,pins,stars,preview):
    direct=branch=='direct'
    image=(OUT/'smoke/direct_images' if preview else CAT) if direct else CAT
    local=(OUT/'smoke/direct_checks' if preview else CAT) if direct else CAT
    first=(OUT/'smoke/detector_search' if preview else CAT) if direct else CAT
    names={'direct':('detector_events.csv.gz','direct_checks.csv.gz','direct_images.csv.gz','direct_image_visits.csv.gz'),
           'signed':('polarity_events.csv.gz','polarity_profiles.csv.gz','polarity_images.csv','polarity_visits.csv.gz')}
    a,b,c,d=names[branch]
    tests={r['event_id']:r for r in source(first/a,pins)}
    contrasts={(r['event_id'],r['mode']):r for r in source(local/b,pins)}
    visits=defaultdict(list)
    for v in source(image/d,pins):
        visits[v['event_id']].append(v)
    for r in source(image/c,pins):
        sid,key=r['source_id'],r['event_id']
        star=stars[sid]
        q=tests.get(key,{})
        flags='source_id sample tic_id new_source nss_class no_nss_solution no_astro_two_body control_tic g_mag flag_bits'
        result={k:star[k] for k in flags.split()}
        data=visits[key]
        assert len(data)==int(r['visits'])
        assert r['tic_id']==star['tic_id']
        measured=[u for u in data if u['selected']=='True']
        peak=max(measured,key=lambda v:float(v['pc4_snr'])) if measured else {}
        result.update(test_id=branch+'_'+key,branch=branch,event_id=key)
        for k in ('kind','priority','single_sector','center_btjd','period_days','duration_days','visits','measured',
                  'pc4_snr','pc4_positive','pc4_other','pc8_snr','native_snr','pc4_best'):
            result[k]=r[k]
        epochs=sorted({int(u['cycle']) for u in data})
        result.update(cycles=' '.join(map(str,epochs)),n_epochs=len(epochs),
                      best_sector=peak.get('sector'),best_cycle=peak.get('cycle'),
                      plus_radius=peak.get('plus_radius' if direct else 'peak_radius'),
                      plus_relative=peak.get('plus_relative' if direct else 'relative_target'),
                      minus_radius=peak.get('minus_radius'),minus_to_plus=peak.get('minus_to_plus'),
                      band=r.get('scale_band') if direct else ('T' if r['tmag'] else None),
                      pc4_ppm=r.get('pc4_equivalent_ppm' if direct else 'pc4_tic_ppm'))
        for mode in ('near','far'):
            x=contrasts[key,mode]
            for k in ['period_days','duration_days','center_btjd']:
                assert float(r[k])==float(x[k])
            for col,src in [('snr','pc4_mean_snr'),('lower_snr','pc4_lower_snr'),
                            ('other','pc4_mean_other'),('native','native_mean_snr'),('measured','measured')]:
                result[mode+'_'+col]=x.get(src)
        result.update(survey_snr=q.get('fit_snr') or x.get('survey_snr'),
                      survey_other=q.get('fit_other_snr') or x.get('survey_other'),
                      score=q.get('score') or x.get('score'),warnings=q.get('warnings'),
                      supported=q.get('supported'),point_q995_ppm=q.get('point_q995_ppm') or x.get('point_q995_ppm'),
                      same_draw_scale=q.get('same_draw_scale') or x.get('scale'))
        why=reasons(result)
        if why:
            yield dict(result,selection='|'.join(why))


def run(smoke,preview):
    assert smoke or not preview
    dest=OUT/('smoke/direct_targets' if smoke else 'direct_targets')
    dest.mkdir(exist_ok=True,parents=True)
    pins={}
    stars={r['source_id']:r for r in source(CAT/'census.csv.gz',pins)}
    rows=[r for branch in (['direct'] if preview else ['direct','signed'])
            for r in collate(branch,pins,stars,preview)]
    assert len(rows)==len({r['test_id'] for r in rows})
    rows.sort(key=lambda r:(not bool(r['control_tic']),r['no_nss_solution']!='True',
                          int(r['source_id']),r['test_id']))
    out=(dest if smoke else CAT)/'direct_targets.csv'
    write(out,rows)
    stats=dict(stars=len({q['source_id'] for q in rows}),tests=len(rows),kinds=Counter(q['kind'] for q in rows),
               reasons=Counter(v for q in rows for v in q['selection'].split('|')),
               no_nss=len({q['source_id'] for q in rows if q['no_nss_solution']=='True'}))
    dump(dest/'checks.json',dict(summary=stats,inputs=pins,files={out.name:sha(out)}))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    run(**vars(cli.parse_args()))

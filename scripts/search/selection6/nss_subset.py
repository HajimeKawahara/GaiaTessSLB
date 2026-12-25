"""Separate missing NSS solutions, previous target lists and usable TESS windows."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from itertools import product

from . import CAT, OUT, dump, sha
from .catalog import write
from .overview import CLAY, FONT, GRID, INK, MUTED, SEA, SLATE, TEXT, line, plt, rows, text

CLASSES = ('absent', 'other', 'astrometric')
HISTORY = ('new', 'previous_empty', 'previous_used')
BASE = ('source_id tic_id period_days g_mag sample channel flag_bits primary_scale '
        'no_nss_solution_or_multiplicity tic_match offset_arcsec requested searched '
        'unavailable no_data usable_sectors window_draws window_positive_draws '
        'window_observable_draws window_repeat_draws window_three_draws window_strength6_draws '
        'window_repeat6_draws positive_single negative_single positive_bls negative_bls '
        'positive_stack positive_window window_neg_pass s5_compatible n_images n_rv_checks '
        'n_review n_caution').split()
CATALOG = ('ra dec eccentricity inclination_deg inclination_error_deg period_error_days '
           'non_single_star other_multiplicity_pairs epoch_rv_flag epoch_astrometry_flag '
           'variability_flag').split()


def category(r):
    if r['no_nss_solution'] == 'True':
        assert r['no_astro_two_body'] == r['new_source'] == 'True'
        group = 'absent'
    else:
        group = 'other' if r['no_astro_two_body'] == 'True' else 'astrometric'
    if r['new_source'] == 'True':
        assert r['prior_photometry'] == 'False'
        return group, 'new'
    return group, 'previous_used' if r['prior_photometry'] == 'True' else 'previous_empty'


def opportunity(r):
    """Each source belongs to one bin. Do not treat the solar proxy as a stellar estimate."""
    if not int(r['searched']):
        return 'no_data'
    if r['primary_scale'] != 'FLAME':
        return 'proxy'
    for col, label in [('positive', 'no_positive_draw'), ('observable', 'missed'), ('repeat', 'one_cycle')]:
        if int(r['window_' + col + '_draws']) == 0:
            return label
    return 'multiple_cycles'


def summary(r):
    q = opportunity(r)
    has = int(r['searched']) > 0
    single = int(r['positive_single']) > 0
    periodic = any(int(r[k]) for k in ('positive_bls', 'positive_stack', 'positive_window'))
    return dict(targets=1, searched=int(has), pairs=int(r['searched']),
                positive_model=int(q in ('missed', 'one_cycle', 'multiple_cycles')),
                covered=int(q in ('one_cycle', 'multiple_cycles')), repeated=int(q == 'multiple_cycles'),
                single=int(single), periodic=int(periodic), either=int(single or periodic),
                priority=int(int(r['n_review']) > 0), caution=int(int(r['n_caution']) > 0))


def member(r, star, checks, weak, coherent, pages):
    """Keep stable event identifiers in review order. A star can have several events."""
    assert r['source_id'] == star['source_id'] and star['no_nss_solution'] == 'True'
    item = {k:r[k] for k in BASE}
    item.update({k:star[k] for k in CATALOG})
    item['opportunity'] = opportunity(r)
    for field in ('event_id', 'decision', 'origin'):
        item['review_' + field] = ' '.join(x[field] for x in checks)
    item['atlas_page'] = ' '.join(pages.get(x['event_id'], '-') for x in checks)
    item['weak_up'] = ' '.join(x['event_id'] for x in weak if x['direction'] == 'up')
    item['weak_down'] = ' '.join(x['event_id'] for x in weak if x['direction'] == 'down')
    item['coherent_inspect'] = coherent.get('inspect', '')
    return item


def matrix(counters):
    result = []
    for key in product((*CLASSES, 'all'), (*HISTORY, 'all')):
        out = Counter({k:0 for k in counters['absent', 'new']})
        for (nss, prior), data in counters.items():
            if key[0] in (nss, 'all') and key[1] in (prior, 'all'):
                out.update(data)
        result.append(dict(nss=key[0], history=key[1], **out))
    return result


def render(counts, bins, rate, smoke, path):
    totals = {(r['nss'],r['history']):r for r in counts}
    full = totals['all', 'all']
    absent = totals['absent', 'all']
    f = plt.figure(figsize=(8.27,11.69), facecolor='white')
    text(f,.067,.954,'SELECTION  6     /     OPENORBIT   +   TESS',9,SEA,bold=True,jp=False)
    text(f,.934,.954,'Gaia DR4   /   NSS',9,MUTED,'right',jp=False)
    line(f,.933)
    text(f,.067,.895,'DR4 NSS に解がない天体をどこまで調べたか',18.5)
    text(f,.067,.854,f"対象 {full['targets']:,} 天体を Gaia の識別番号で照合。過去の探査は Selection 1〜5 を合算。",9.5,TEXT)
    text(f,.067,.802,'NSS 解と過去の TESS 探査の重なり',12)
    for x,label in zip((.492,.637,.789,.934),('今回初めて','既出・測光なし','既出・測光あり','合計')):
        text(f,x,.763,label,8.4,MUTED,'right')
    line(f,.748)
    for i,(key,label) in enumerate(zip((*CLASSES,'all'),
            ('照合した全表で解なし','その他の NSS 解のみ','位置天文の二体解あり','合計'))):
        y = .723-.033*i
        color = SEA if not i else INK
        text(f,.067,y,label,10,color)
        for x,h in zip((.492,.637,.789,.934),(*HISTORY,'all')):
            n = totals[key,h]['targets']
            text(f,x,y,f'{n:,}',10.5,color,'right',i in (0,3),False)
        if i == 2:
            line(f,y-.016)
    text(f,.067,.588,'「解なし」には多重星のフラグがある天体も含む。既出の測光の有無は過去の探査で判定した。',8.5,MUTED)
    line(f,.561)
    text(f,.067,.528,f"全表で解のない {absent['targets']:,} 天体での観測機会",12)
    text(f,.067,.495,'OpenOrbit の軌道を誤差の範囲で変え、増光が見込める合の時刻と TESS 観測を照合した。',8.8,TEXT)
    labels = ('今回の有効な測光なし','恒星の値に太陽の値を代用','増光を予測する軌道標本なし',
              '予測した合に十分な観測なし','合の観測機会は最大 1 回','合の観測機会が 2 回以上')
    kinds = ('no_data','proxy','no_positive_draw','missed','one_cycle','multiple_cycles')
    x0 = .452
    scale = .375 / max(1, max(bins.values(),default=0))
    for i,(key,label) in enumerate(zip(kinds,labels)):
        y = .454-i*.032
        n = bins[key]
        color = SLATE if i < 4 else SEA
        text(f,.067,y,label,9.3,TEXT)
        f.add_artist(plt.Rectangle((x0,y-.0075),.375,.015,transform=f.transFigure,fc=GRID,lw=0))
        f.add_artist(plt.Rectangle((x0,y-.0075),scale*n,.015,transform=f.transFigure,fc=color,lw=0))
        text(f,.934,y,f'{n:,}',10.5,color,'right',True,False)
    text(f,.067,.254,'各天体は 1 行のみ。条件を満たす軌道標本のうち、合の観測機会が最も多い場合を採用。',8.5,MUTED)
    text(f,.067,.233,'「観測可能」は予測窓とその前後の測光点が十分な場合を示す。実際に増光したかは別に評価する。',8.5,MUTED)
    line(f,.205)
    text(f,.067,.174,'初期の信号と感度',11.5)
    text(f,.067,.142,f"正の単発信号は {absent['single']:,} 天体、周期・合の重ね合わせでは {absent['periodic']:,} 天体。重複を除くと {absent['either']:,} 天体。",9.1)
    if rate:
        a, b = (rate[k] for k in ('isolated','periodic'))
        text(f,.067,.113,f"この集団の一部に 1,000 ppm の信号を入れた試験で、単発 {a[0]}/{a[1]}、周期 {b[0]}/{b[1]} を回収した。",9.1)
    text(f,.067,.086,'初期の信号には変光や画像の混入も含む。個別の判定と図のページは nss_missing.csv を参照。',8.5,MUTED)
    line(f,.058)
    text(f,.067,.034,'Gaia, DPAC, TESS, MAST   /   OpenOrbit v2.4',8,MUTED,jp=False)
    text(f,.934,.034,'試験用部分標本' if smoke else 'Selection 6    探査開始 2026-12-23 UTC',8,CLAY if smoke else MUTED,'right')
    f.savefig(path,metadata=dict(Title='OpenOrbit | DR4 NSS',Creator='GaiaTessSLB',
              CreationDate=datetime(2026,12,23,tzinfo=timezone.utc)))
    plt.close(f)


def run(smoke):
    root = OUT/'smoke/catalog' if smoke else CAT
    files = {'coverage':root/'coverage.csv', 'reviews':root/'dispositions.csv',
             'targets':CAT/'targets.csv', 'recovery':OUT/'injections/recovery.csv'}
    if not smoke:
        files.update(pages=CAT/'atlas.csv', weak=CAT/'weak_singles.csv',
                     coherent=CAT/'coherent_review.csv')
    pins = {k: sha(path) for k,path in files.items()}
    targets = {r['source_id']:r for r in rows(files['targets']) if r['no_nss_solution']=='True'}
    checks, weak = defaultdict(list), defaultdict(list)
    for r in rows(files['reviews']):
        checks[r['source_id']].append(r)
    pages, coherent = {}, {}
    if not smoke:
        pages = {r['event_id']:r['page'] for r in rows(files['pages'])}
        for r in rows(files['weak']):
            weak[r['source_id']].append(r)
        coherent = {r['source_id']:r for r in rows(files['coherent'])}
    counters = defaultdict(Counter)
    seen = set()
    subset = []
    for r in rows(files['coverage']):
        sid = r['source_id']
        assert sid not in seen
        seen.add(sid)
        key = category(r)
        counters[key].update(summary(r))
        if key[0] == 'absent':
            subset.append(member(r,targets[sid],checks[sid],weak[sid],coherent.get(sid,{}),pages))
    if not smoke:
        assert seen.issuperset(targets) and len(subset) == len(targets) == 6644
    counts = matrix(counters)
    assert counts[-1]['targets'] == len(seen)
    bins = Counter(x['opportunity'] for x in subset)
    rate = {r['method']:[int(r['recovered_1000']),int(r['tested'])]
            for r in rows(files['recovery']) if r['subset']=='no_nss' and r['mag']=='-1'}
    assert set(rate) == {'isolated','periodic'}
    subset.sort(key=lambda a: ('individual' not in a['review_origin'],not a['review_origin'],
                 a['coherent_inspect'] != 'True',not a['weak_up'],not int(a['searched']),
                 float(a['period_days']),int(a['source_id'])))
    write(root/'nss_missing.csv',subset)
    write(root/'nss_breakdown.csv',counts)
    render(counts,bins,rate,smoke,root/'nss_missing.pdf')
    outputs = {name:sha(root/name) for name in ('nss_missing.csv','nss_missing.pdf','nss_breakdown.csv')}
    dump((root if smoke else OUT)/'nss_subset.json',
         dict(preliminary=smoke, inputs=pins, outputs=outputs, font=sha(FONT),
              recovered=rate, opportunity=bins, stars=len(subset)))
    print(counts[-1], bins, rate)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    run(**vars(cli.parse_args()))

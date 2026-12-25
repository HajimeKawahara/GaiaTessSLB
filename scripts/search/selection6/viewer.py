"""Build the local Japanese event index and a portable, exact-ID CSV.

Read the per-sample decisions and link the exact event to its page, including
the top/bottom slot. Keep different events on the same star separate. The
per-visit diagram uses the measured, unmasked image data at a fixed clock.
"""
import argparse
from collections import defaultdict,Counter
import json
from pathlib import Path

from . import CAT,OUT,dump,sha
from .catalog import write
from .epoch_checks import pin
from .overview import rows
from .roster import index

GUIDES={'232617745':'gaia_spectra.pdf#page=2','101774986':'faint/tic101774986.pdf',
        '193869596':'gaia_spectra.pdf#page=3','47641816':'tic47641816.pdf','274625582':'tic274625582.pdf','425703690':'revisited.pdf',
        '8919204':'asteroid_15283.pdf','293339885':'faint/tic293339885.pdf',
        '398879802':'nss_repeats.pdf','198382838':'dip_masks.pdf'}
TYPE={'single':'単発','periodic':'周期','stack':'重ね合わせ','window':'予測窓'}
NAMES={'hold':'保留','follow_up':'追加検証','reference':'対照','weak':'弱い信号',
       'extraction':'測光法に依存','geometry':'通過条件','blend':'近傍星','timing':'軌道時刻',
       'tidal_variability':'潮汐変光','limited_visits':'観測不足','common_event':'比較星と共通',
       'displaced':'位置ずれ','variable':'変光','insufficient':'情報不足','ambiguous':'不確か',
       'eclipse':'食の影響','asteroid':'小惑星','rv_phase':'視線速度と不一致',
       'shared_brightening':'同時増光','repeat_not_seen':'反復を確認できず','dip':'減光の影響',
       'image_shift':'画像の移動','scale':'物理条件','isolated':'単発のみ','repeat_check':'反復要確認'}


def data(sample,preview,pins):
    root=CAT if sample=='main' else CAT/sample
    def keyed(name,by='event_id'):
        path=root/(name+'.csv')
        pin(pins,path)
        return index(path,by)
    decisions=keyed('dispositions')
    locations=keyed('atlas')
    pin(pins,root/'atlas.pdf')
    assert {k for k,r in decisions.items() if r['atlas']=='1'}==locations.keys()
    stars=keyed('targets','source_id')
    singles=keyed('single_images')
    single_orbits=keyed('single_epochs')
    images=keyed('repeat_images')
    repeated=keyed('repeat_epochs')
    if sample=='main':
        repeated.update({k:dict(repeated[k],**r) for k,r in keyed('repeat_refined').items()})
    masks=keyed('dip_masks')
    groups=defaultdict(list)
    file=root/'image_visits.csv.gz'
    pin(pins,file)
    for v in rows(file):
        if v['event_id'] in decisions:
            groups[v['event_id']].append(v)
    prefix='' if sample=='main' else sample+'/'
    for key,r in decisions.items():
        sid=r['source_id']
        tic=r['tic_id']
        t=stars[sid]
        assert sid.isdigit() and tic.isdigit()
        assert all(t[k]==r[k] for k in ('new_source','no_nss_solution','no_astro_two_body'))
        assert r['kind'] in TYPE and r['decision'] in NAMES,(r['kind'],r['decision'])
        slot=locations.get(key)
        if slot:
            assert slot['source_id']==sid and slot['tic_id']==tic and slot['kind']==r['kind']
        single=r['kind']=='single'
        image=(singles if single else images).get(key,{})
        astro=(single_orbits if single else repeated).get(key,{})
        if astro:
            assert astro['source_id']==sid and astro['tic_id']==tic
        mask=masks.get(key,{})
        entries=[image] if single and image else groups[key]
        if not single and image:
            assert len(entries)==int(image['wanted'])
        if not image:
            assert r['priority'] in ('screen','reference') and not entries
        visits=[]
        for v in sorted(entries,key=lambda z:float(z['center_btjd'])):
            assert v['source_id']==sid and v['tic_id']==tic
            snr=round(float(v['pc4_snr']),3) if v['pc4_snr'] else None
            visits.append([int(v['sector']),round(float(v['center_btjd']),5),snr])
        more=GUIDES.get(tic,'')
        if more and not (CAT/more.split('#')[0]).is_file():
            if not preview:
                raise FileNotFoundError(CAT/more)
            more=''
        item={k:r[k] for k in ('event_id','source_id','tic_id','new_source','prior_photometry',
            'previous_selection','no_astro_two_body','no_nss_solution','kind','priority','decision',
            'origin','rationale_ja','period_days','center_btjd','fit_duration_days','fit_snr',
            'fit_cycles','fit_positive','fit_ppm','fit_err','preferred_width')}
        item.update(sample=t['sample'],g_mag=t['g_mag'],flag_bits=t['flag_bits'],
            astro_class=t['nss_class'],nss_two_body=t['nss_two_body'],period_origin=t['period_days'],
            method=TYPE[r['kind']],label=NAMES[r['decision']],atlas_file=prefix+'atlas.pdf' if slot else '',
            page=slot['page'] if slot else '',position=slot['position'] if slot else '',guide=more,
            pc4_snr=image.get('pc4_snr'),pc4_other_snr=image.get('pc4_other_snr'),
            masked_snr=mask.get('pc4_snr'),masked_other_snr=mask.get('pc4_other_snr'),
            fixed_delta=astro.get('fixed_delta'),valid_rv=astro.get('valid_rv'),transits=astro.get('transits'))
        item.update(update_ja='',update_file='')
        if tic=='232617745':
            item.update(update_ja='分光では予測と反対の向きに速度が変わる。初回保留後に優先度を下げた。旧資料の予測日は検証前の値。',update_file='gaia_spectra.pdf#page=2')
        elif tic=='193869596':
            item.update(update_ja='画像から再検出した別の時刻でも検査。暗い伴星なら予想される大きな視線速度変化が分光に見えない。',update_file='gaia_spectra.pdf#page=3')
        elif tic=='274625582':
            item.update(update_ja='初回の周期では予測が弱い。別の 40.75564 日の解では画像で 12 回の増光が重なる。Gaia 単独の時刻と近接星の影響から保留。',update_file='followup_274625582.pdf')
        elif tic=='425703690':
            item.update(update_ja='Selection 5 の S5-0182 と同じ増光。新しい観測回の追加には該当しない。',update_file='selection6.pdf#page=4')
        yield item,visits


def run(smoke,preview):
    assert not preview or smoke
    dest=OUT/('smoke/viewer' if smoke else 'viewer')
    dest.mkdir(exist_ok=True,parents=True)
    out=dest if smoke else CAT
    pins={}
    file=Path(__file__).with_name('viewer.html')
    pin(pins,file)
    items=[]
    for sample in ('main','edge','faint'):
        items.extend(data(sample,preview,pins))
    def rank(pair):
        r,_=pair
        return (r['decision']!='hold',r['decision']!='reference',r['origin']!='individual',
                r['no_nss_solution']!='True',r['decision'],int(r['tic_id']),r['event_id'])
    items.sort(key=rank)
    summary=[r for r,_ in items]
    assert len({r['event_id'] for r in summary})==len(summary)==328
    links={r[k].split('#')[0] for r in summary for k in ('guide','update_file') if r[k]}
    if not preview:
        links.update(('selection6.pdf','without_nss.csv'))
        for name in links:
            pin(pins,CAT/name)
    write(out/'inspection.csv',summary)
    content=json.dumps(dict(rows=[dict(r,visits=v) for r,v in items],preview=preview),
                       ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<',r'\u003c')
    template=file.read_text()
    assert template.count('@@SURVEY@@')==1 and '</script' not in content.lower()
    page=template.replace('@@SURVEY@@',content)
    (out/'inspect.html').write_text(page)
    info=dict(entries=len(summary),stars=len({r['source_id'] for r in summary}),links=sum(bool(r['page']) for r in summary),
         absent=len({r['source_id'] for r in summary if r['no_nss_solution']=='True'}),
         visits=sum(len(v) for _,v in items),types=Counter(r['kind'] for r in summary),bytes=len(page.encode()))
    files={name:sha(out/name) for name in ('inspection.csv','inspect.html')}
    dump(dest/'checks.json',dict(summary=info,inputs=pins,files=files))
    print(info,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    run(**vars(cli.parse_args()))

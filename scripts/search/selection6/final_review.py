"""Final source-level index of the completed Selection 6 reading tables.

One row per DR4 identifier. Do not merge clocks or re-fit measurements.
Record the judgment, links to its original tests and the sign comparison
on that star. The index is inclusive of controls and inspected false alarms.
"""
import argparse
from collections import defaultdict,Counter

from . import CAT,OUT,dump,sha
from .catalog import write
from .census import source
from .highlights import FEATURED


# The short text is also printed next to each of the 19 exact wide clocks.
REASONS={
    '138124593':'観測区間を外すと弱い',
    '96360176':'画像で弱い',
    '81683499':'近傍星の分離後に負',
    '274824216':'近傍星の分離後に負',
    '291297804':'画像と軌道の両方で弱い',
    '155530587':'最強回に依存',
    '56033923':'軌道に警告、保留',
    '274128791':'近傍星の分離後に弱い',
    '411645378':'増光の前後と整合せず',
    '1964441':'単発、画像で弱い',
    '133200508':'単発、時刻の制約が厳しい',
    '294764291':'画像で弱い',
    '42864323':'軌道と時刻が不整合',
    '465048202':'軌道と時刻が不整合',
    '167891715':'時間相関を含めると弱い',
    '350621393':'時間相関を含めると弱い',
    '361862543':'近傍星の分離後に負',
    '58954973':'軌道と時刻が不整合',
    '356302597':'近傍星の分離後に弱い',
}

DETAIL={
    '274625582':'priority',
    '382302753':'hold',
    '56033923':'hold',
    '441804342':'hold',
    '140968070':'hold',
    '341423967':'limited',
    '428332037':'blend',
    '416192952':'weak',
    '236934780':'weak',
    '357498223':'weak',
    '147806721':'weak',
    '425703690':'prior_single',
    '232617745':'velocity',
    '158795331':'archive',
    '271347126':'variable',
}

NOTES={
    '76197997':'深い食に伴う変化があり、時間相関を含めた画像検査では増光が残らない。',
    '287273334':'食の周囲で基準光度が変化する。画像で時間相関を扱うと増光の再現性が低い。',
    '463311563':'食の影響が大きく、画像に対する別の基準光度の推定では減光になる。',
    '274128791':'約 90.48 日。時間相関を含めても増光が残るが、近傍星と同時に測ると S/N 0.66。',
    '356302597':'約 24.97 日。近傍星と同時に測ると S/N 0.26。OpenOrbit にも警告がある。',
    '465048202':'約 47.32 日。増光を固定した軌道では χ² が約 29 増加し、近傍星の分離後は S/N 1.45。',
    '138124593':'約 12.57 日。時間相関を含めて最強セクターを外すと S/N 1.75。中央通過を固定すると χ² が約 11 増える。',
    '41594984':'観測期を外す検査を通ったのは減光側。増光の予測を確認する証拠にならない。',
    '1209056776':'観測期を外すと正の振幅だが、近傍星を分けると弱くなり、OpenOrbit にも複数の警告がある。',
    '60961283':'約 133.78 日。周辺の外れ値を除いた 3 回の測光にも正の信号が残る。旧選定と重複。今回の広域候補としての画像・軌道の一括検証は未完了。',
    '188628555':'約 24.65 日。周辺の外れ値を除いた 6 回の測光でも約 +530 ppm。今回の広域候補としての画像・軌道の一括検証は未完了。',
    '198357385':'約 279.51 日。測れた 3 回では外れ値を除いても約 +609 ppm。旧選定と重複。今回の広域候補としての画像・軌道の一括検証は未完了。',
    '422679971':'約 121.21 日。外れ値の扱いによって振幅が変わる。今回の広域候補としての画像・軌道の一括検証は未完了。',
    '40055436':'約 177.63 日。旧選定と重複し、振幅が大きい。今回の広域候補としての画像・軌道の一括検証は未完了。',
}

BASIC=('source_id tic_id sample g_mag ra dec new_source previous_selection prior_photometry '
       'no_nss_solution no_nss_solution_or_multiplicity no_astro_two_body nss_two_body '
       'flag_bits total_sectors no_data period_days period_error_days').split()


def gather(pins):
    read=lambda file:source(CAT/file,pins)
    stars={r['source_id']:r for r in read('census.csv.gz')}
    identifiers={q['tic_id']:sid for sid,q in stars.items() if q['tic_id']}
    assert len(stars)==74620 and all(k in identifiers for k in NOTES)
    marked={identifiers[k]:(label,note) for k,label,note,_ in FEATURED}
    checks={r['source_id']:r for r in read('rise_sources.csv')}
    assert {q['tic_id'] for q in checks.values()}==set(REASONS)
    evidence=defaultdict(lambda:defaultdict(list))
    def add(tag,r):
        sid=r['source_id']
        assert stars[sid]['tic_id']==r['tic_id']
        evidence[sid][tag].append(r)
    for parent in ['', 'faint/', 'edge/']:
        for r in read(parent+'dispositions.csv'):
            add('initial',r)
    negative=Counter()
    bias={q['test_id']:q for q in read('wide_bias_tests.csv.gz')}
    for v in read('wide_clocks.csv.gz'):
        if v['pass_cuts']!='True':
            continue
        if v['sign']=='-1':
            negative[v['source_id']]+=1
        else:
            b=bias[v['test_id']]
            assert b['source_id']==v['source_id']
            add('wide',dict(v,clipped=b['clipped_z'],persistent=b['persistent']))
    for tag,name in [('direct','follow_review.csv.gz'),('sampled','pulse_review.csv.gz'),
                     ('pair','pair_findings.csv'),('earlier','earlier_panel.csv')]:
        for v in read(name):
            if v['sign']=='1':
                add(tag,v)
    for v in read('nss_followup.csv'):
        add('season',v)
    for sid in set(marked)|{identifiers[tic] for tic in NOTES}:
        evidence[sid]
    return stars,evidence,marked,checks,negative


def assessment(star,d,featured,wide):
    tic=star['tic_id']
    if star['control_tic']:
        return 'reference',featured[0],featured[1]
    if featured:
        return DETAIL.get(tic,'caution'),*featured
    if tic in NOTES:
        if d.get('wide') and not wide:
            return 'partial','広域検査未完了',NOTES[tic]
        return 'caution','判断に注意',NOTES[tic]
    if wide:
        return 'insufficient','増光の根拠不足',REASONS[tic]+'。詳しい数値は rise_checks.csv に収録。'
    if d.get('wide'):
        kept=sum(q['persistent']=='True' for q in d['wide'])
        z=[float(q['clipped']) for q in d['wide'] if q['clipped']]
        note=f'広域の増光条件を通過。周辺の外れ値を除いた測光で {len(d["wide"])} 規則中 {kept} 規則に信号が残った。'
        if not z:
            note='広域の増光条件を通過。基準光度の再検査に必要なデータが不足。'
        return 'partial','広域検査未完了',note+'この広域候補の画像・軌道の一括検証は未完了。'
    if d.get('initial'):
        # Quote the original reasons without merging distinct signals.
        return 'initial','初回判定を維持',' ／ '.join(dict.fromkeys(q['rationale_ja'] for q in d['initial']))
    if d.get('season'):
        q,=d['season']
        assert q['forecast']!='True' and q['double_clean']!='True'
        msg='時期を外す予測と軌道・測光の総合条件を満たさない。'
        if q['season_screen']=='True':
            msg='時期を外す予測の予備条件は通るが、軌道・測光の総合条件を満たさない。'
        elif q['scaled']=='True':
            msg='振幅の目安には合うが、観測期を外した予測を含む総合条件を満たさない。'
        elif q['double_scale']=='True':
            msg='2 回分は振幅の目安に合うが、両回の独立した確認が不足。'
        return 'insufficient','観測期別の根拠不足',msg
    if d.get('sampled'):
        a=d['sampled']
        if any(q['stable_separated']=='True' for q in a):
            return 'limited','保留','分離後にも信号があるが、位置または時刻をずらした試験で裏付けに欠ける。'
        if any(q['stable']=='True' for q in a):
            return 'insufficient','分離後の根拠不足','時間相関を考慮すると残る増光があるが、近傍星の分離後まで一貫しない。'
        return 'insufficient','増光の根拠不足',f'軌道から選んだ {len(a)} 通りの増光時刻で、反復・時間相関・軌道の総合条件を満たす例がない。'
    if d.get('pair'):
        a=d['pair']
        if not any(q['both']=='True' for q in a):
            return 'insufficient','反復の根拠不足','増光ペアからの周期では、画像・軌道・振幅・位置を同時に満たす候補がない。'
        return 'limited','補助判定のみ','増光ペアの補助条件に合う時刻があるが、独立な裏付けはない。'
    if d.get('direct'):
        a=d['direct']
        if any(q['sides_central9']=='True' for q in a):
            return 'limited','条件付き','前後の比較と中央通過の時刻条件に合う例があるが、単独で採用する根拠は不足。'
        return 'insufficient','時刻・形状の根拠不足',f'画像再測光 {len(a)} 件で、前後の比較と中央通過の時刻条件を両方満たす例がない。'
    assert d['earlier']
    return 'archive','過去の測光で検査','Kepler または K2 の測光で抽出。追加の Gaia 時系列との照合は未完了。'


def summarize(stars,evidence,marked,checks,negative):
    rows=[]
    for sid,d in evidence.items():
        s=stars[sid]
        wide=checks.get(sid)
        code,title,note=assessment(s,d,marked.get(sid),wide)
        item=dict(source_id=sid,tic_id=s['tic_id'],assessment=code,label_ja=title,reason_ja=note)
        item.update({k:s[k] for k in BASIC})
        item.update(controls=s['control_tic'],panels=' '.join(sorted(d)),wide_dip_rules=negative[sid],
                    wide_status='reviewed' if wide else 'reference' if s['control_tic'] else
                       'follow_up_incomplete' if d.get('wide') else 'no_rise_trigger' if int(s['total_sectors']) else 'no_data',
                    wide_reasons=REASONS.get(s['tic_id'],''),
                    wide_rules=' '.join(q['statistic'] for q in d.get('wide',[])),
                    wide_clocks_checked=wide['clocks'] if wide else '',
                    same_clock_quiet=wide['quiet_scale'] if wide else '',
                    initial_decisions=' '.join(q['decision'] for q in d.get('initial',[])))
        for name in ('initial','direct','wide','sampled','season','pair','earlier'):
            item[name+'_ids']=' '.join(q['event_id' if name=='initial' else 'test_id'] for q in d.get(name,[]))
        assert item['label_ja'] and item['reason_ja'] and item['panels']
        rows.append(item)
    order={'priority':0,'hold':1,'reference':2,'limited':3,'velocity':4,'prior_single':5,
           'blend':6,'caution':7,'archive':8,'partial':9,'initial':10,'insufficient':11,'weak':12,'variable':13}
    return sorted(rows,key=lambda r:(order[r['assessment']],not r['wide_reasons'],int(r['source_id'])))


def status(pins,stars,candidates):
    read=lambda x:source(CAT/x,pins)
    wide={v['source_id']:v for v in read('wide_targets.csv.gz') if v['no_nss_solution']=='True'}
    archive={v['source_id']:v for v in read('kepler_coverage.csv') if v['no_nss_solution']=='True'}
    by_id={v['source_id']:v for v in candidates}
    for sid,r in stars.items():
        if r['no_nss_solution']!='True':
            continue
        a=by_id.get(sid,{})
        t=wide.get(sid,{})
        assert bool(t)==bool(int(r['total_sectors']))
        item={k:r[k] for k in BASIC}
        item.update(tess_status='searched' if t else r['no_data'],candidate_index=bool(a),
                    label_ja=a.get('label_ja',''),wide_rise_rules=a.get('wide_rules',''),
                    grid=t.get('grid_origin',''),pair_tests=t.get('pair_tests',''))
        for sign in ('rise','dip'):
            tags=[k[:-len('_'+sign+'_pass_cuts')] for k,v in t.items()
                  if k.endswith('_'+sign+'_pass_cuts') and v=='1']
            item['passing_'+sign]=' '.join(tags)
            if sign=='rise':
                assert set(tags)==set(item['wide_rise_rules'].split())
        b=archive.get(sid,{})
        item.update(mission=b.get('mission',''),archive_id=b.get('number',''),archive_sections=b.get('usable',''))
        yield item


def run(smoke):
    folder=(OUT/'smoke' if smoke else OUT)/'final_review'
    folder.mkdir(exist_ok=True,parents=True)
    pins={}
    args=gather(pins)
    cases=summarize(*args)
    absent=list(status(pins,args[0],cases))
    assert len(absent)==9920 and len(cases)==len({q['source_id'] for q in cases})
    files={}
    for name,items in [('final_candidates.csv',cases),('nss_status.csv.gz',absent)]:
        path=(folder if smoke else CAT)/name
        write(path,items)
        files[name]=sha(path)
    stats=dict(stars=len(cases),counts=Counter(q['assessment'] for q in cases),
               wide=Counter(q['wide_status'] for q in cases),
               nss=Counter(r['tess_status'] for r in absent),
               rises=sum(bool(q['passing_rise']) for q in absent),
               dips=sum(bool(q['passing_dip']) for q in absent),
               earlier=sum(bool(r['mission']) for r in absent))
    dump(folder/'checks.json',dict(inputs=pins,files=files,summary=stats))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    run(**vars(cli.parse_args()))

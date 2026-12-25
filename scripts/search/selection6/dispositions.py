"""Join text reviews to stable event IDs, keeping automated warnings explicit."""
import argparse
import csv
import gzip
from collections import Counter
from pathlib import Path

from . import CAT,OUT,CONTROL,dump,sha
from .roster import records,index
from .catalog import write

NOTES=Path(__file__).with_name('review_notes.csv')
ACTIONS={'reference','hold','follow_up','extraction','geometry','blend','timing','tidal_variability',
         'limited_visits','common_event','displaced','weak','variable','insufficient','ambiguous','eclipse','asteroid'}
HEAD=('event_id','source_id','tic_id','kind','priority','new_source','prior','previous_selection','prior_photometry',
      'no_astro_two_body','no_nss_solution','no_nss_solution_or_multiplicity',
      'nss_two_body','period_days','gaia_period_days','center_btjd','score','preferred_width',
      'fit_duration_days','fit_ppm','fit_err','fit_snr','fit_cycles','fit_positive','fit_other_snr',
      'warnings','rv_outcome','rv_delta_chi2','rv_clean_delta_chi2','rv_chi2dof','common_events',
      'image_status','aperture_ppm','fixed_sky_ppm','offset_pix','half_motion_pix')


def explanation(r):
    if r['rv_tension']=='True':
        return ('rv_phase','Gaia RVに合の時刻を課すと適合度が悪化する。',
                'The local fits to usable Gaia velocities favor a different conjunction time.')
    if r['common_flag']=='True':
        return ('shared_brightening','比較星にも同時増光あり。',
                'Other targets on the same camera or CCD show a simultaneous brightening.')
    if r.get('unseen_repeats')=='True':
        return ('repeat_not_seen','他の観測機会で同じ強さの反復を確認できない。',
                'The other sampled opportunities do not support a repeat of the same amplitude.')
    if r['negative_flag']=='True':
        return ('dip','近接した減光または位相を合わせると見える減光あり。食の影響を要確認。',
                'Nearby or recurring dips need an eclipse check before interpreting the brightening.')
    if r.get('moving')=='True' or r.get('displaced')=='True':
        return ('image_shift','差分像の位置ずれまたは移動を検出。',
                'The difference signal is displaced or moves during the event.')
    if r['same_draw_scale']!='True':
        return ('scale','選択した幅で、時刻・幅・光度が同時に合う物理スケールを確認できない。',
                'At the selected width no sampled geometry supports the measured time, duration and height together.')
    if r['kind']=='single':
        return ('isolated','単発のため、画像・反復の追加検証を要する。',
                'This single event needs additional imaging and recurrence checks.')
    return ('repeat_check','繰り返しの回数、強さ、他の処理での再現性を要確認。',
            'Check the number of visits, strength after omitting the best cycle and recovery with other extractions.')


def combine(r,note):
    row={k:r.get(k,'') for k in HEAD}
    if note is not None:
        assert note['event_id']==r['event_id']
        if note['decision']=='reference':
            assert int(row['source_id']) in CONTROL
        return dict(row,origin='individual',decision=note['decision'],rationale_ja=note['rationale_ja'],
                    caption=note['caption'],atlas=1)
    flag,ja,en=explanation(r)
    # Lower priority rows are screening notes, without human promotion.
    return dict(row,origin='automatic',decision=flag,rationale_ja=ja,caption=en,
                atlas=int(r['priority']!='screen'))


def run(smoke):
    directory=OUT/'smoke/catalog' if smoke else CAT
    notes=index(NOTES,key='event_id')
    for note in notes.values():
        assert note['decision'] in ACTIONS and note['caption'] and note['rationale_ja']
    reference={r['event_id'] for r in records(directory/'controls.csv')}
    assert len(reference)==4 and {k for k,v in notes.items() if v['decision']=='reference'}==reference
    evaluations=[]
    missing=[]
    matched=set()
    with gzip.open(directory/'events.csv.gz','rt') as stream:
        for r in csv.DictReader(stream):
            key=r['event_id']
            if key not in notes and r['priority'] not in ('review','caution'):
                continue
            if key in notes:
                assert key not in matched
                matched.add(key)
            elif r['priority']=='review':
                missing.append((key,r['tic_id'],r['warnings']))
            evaluations.append(combine(r,notes.get(key)))
    extra=set(notes)-matched
    if extra or missing:
        print('Notes outside current set',sorted(extra),flush=True)
        print('Need review',missing,flush=True)
        assert smoke
    evaluations.sort(key=lambda r:(
        r['decision']!='reference',r['decision'] not in ('hold','follow_up'),r['origin']!='individual',
        r['priority']!='review',r['no_nss_solution']!='True',r['new_source']!='True',
        r['decision'],r['event_id']))
    write(directory/'dispositions.csv',evaluations)
    result=dict(events=len(evaluations),targets=len({r['source_id'] for r in evaluations}),
                individual=len(matched),individual_targets=len({r['source_id'] for r in evaluations if r['origin']=='individual'}),
                individual_decisions=Counter(r['decision'] for r in evaluations if r['origin']=='individual'),
                automatic=Counter(r['decision'] for r in evaluations if r['origin']=='automatic'),
                notes=sha(NOTES),table=sha(directory/'dispositions.csv'))
    dump(directory/'reviews.json',result)
    print(result)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    run(cli.parse_args().smoke)

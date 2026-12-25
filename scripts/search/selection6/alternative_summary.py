"""Reconcile the lower-threshold coherent sample against the blind repeats.

These are sensitivity checks. The same physical star and the same
exposures may enter both searches. No row below replaces a survey decision.
"""
import argparse
from collections import Counter

from . import CAT,OUT,dump,sha
from .alternate_inputs import selected
from .catalog import write
from .census import BATCH
from .epoch_checks import pin
from .roster import index,records
from .repeat_support import flags,tally,value,PHOTOMETRIC,ORBITAL


def compare(sample,pins,preview):
    cat,base,_=BATCH[sample]
    def read(name):
        where=base/'smoke'/name if preview and name.startswith('alternative_') else cat
        path=where/(name+'.csv')
        pin(pins,path)
        return index(path)
    reviews=read('coherent_review')
    selected_ids={sid for sid,r in reviews.items() if selected(r)}
    image,mask,gaia=[read('alternative_'+name) for name in ('images','filters','orbits')]
    blind=cat/'repeated.csv'
    pin(pins,blind)
    repeats=Counter(r['source_id'] for r in records(blind))
    common=image.keys()&mask.keys()&gaia.keys()
    assert common<=selected_ids
    if not preview:
        assert common==image.keys()==mask.keys()==gaia.keys()==selected_ids
    for sid in sorted(common,key=int):
        q,i,m,g=(d[sid] for d in (reviews,image,mask,gaia))
        for r in (i,m,g):
            assert r['event_id']==sid+'_coherent' and r['tic_id']==q['tic_id']
            assert r['period_days']==q['up_period'] and r['no_nss_solution']==q['no_nss_solution']
        assert i['wanted']==q['up_cycles']==m['visits']==g['wanted']
        assert i['measured']==m['original_cycles']==g['measured']
        assert i['center_btjd']==q['up_center']==g['center_btjd']
        assert i['fit_duration_days']==q['up_width']==g['fit_duration_days']
        cols=('event_id source_id tic_id sample priority new_source no_nss_solution no_astro_two_body '
              'flag_bits period_days center_btjd fit_duration_days up_shift_ge up_score up_cycles up_predicted_ppm '
              'inspect dip_warning control_tic').split()
        row={k:i[k] for k in cols}
        row.update(g_mag=q['g_mag'],blind_clocks=repeats[sid],photo_ppm=q['up_ppm'],photo_err=q['up_error'],
            measured=i['measured'],native_snr=value(i,'native_snr'),pc4_snr=value(i,'pc4_snr'),
            pc4_other_snr=value(i,'pc4_other_snr'),pc8_snr=value(i,'pc8_snr'),masked=m['masked'],
            masked_cycles=m['pc4_cycles'],masked_ppm=value(m,'pc4_ppm'),masked_err=value(m,'pc4_err'),
            masked_snr=value(m,'pc4_snr'),masked_other_snr=value(m,'pc4_other_snr'),
            masked_pc8_snr=value(m,'pc8_snr'),masked_pc8_other_snr=value(m,'pc8_other_snr'),
            left=value(m,'prf_left_snr'),right=value(m,'prf_right_snr'),
            both_sides_snr=value(m,'prf_lower_snr'),both_other_snr=value(m,'prf_lower_other_snr'),
            orbit_converged=all(g.get(k)=='True' for k in ('free_converged','fixed_converged',
                                'central_converged','nested','fixed_ordered')))
        for k in ['transits','valid_rv','free_chi2dof','fixed_delta','central_delta','fixed_b',
                  'fixed_mass','fixed_point_ppm','gaia_snr','gaia_other_snr']:
            row[k]=value(g,k)
        row.update(mass_scale=g.get('mass_scale'))
        a,b,c=flags(row,2.,9.)
        row.update(other_check=a,side_check=b,time_check=c,combined_check=a and b and c)
        yield row


def run(smoke,preview,parts):
    assert smoke or not (parts or preview)
    groups=parts or list(BATCH)
    dest=OUT/('smoke/alternative_summary' if smoke else 'alternative_summary')
    dest.mkdir(exist_ok=True,parents=True)
    cat=dest if smoke else CAT
    pins,hashes={},{}
    all_rows=[r for s in groups for r in compare(s,pins,preview)]
    assert len(all_rows)==len({r['source_id'] for r in all_rows})
    all_rows.sort(key=lambda r:(not r['combined_check'],r['priority']!='reference',
                    r['no_nss_solution']!='True',-float(r['up_score']),r['source_id']))
    grid=[tally(all_rows,t,d) for t in PHOTOMETRIC for d in ORBITAL]
    for name,rows in [('alternative_summary.csv',all_rows),('alternative_sensitivity.csv',grid)]:
        write(cat/name,rows)
        hashes[name]=sha(cat/name)
    info=dict(sources=len(all_rows),also_blind=sum(bool(r['blind_clocks']) for r in all_rows),
              distinct=sum(not r['blind_clocks'] for r in all_rows),
              visits=sum(int(r['up_cycles']) for r in all_rows),measured=sum(int(r['measured']) for r in all_rows),
              no_nss=sum(r['no_nss_solution']=='True' for r in all_rows),
              no_astro=sum(r['no_astro_two_body']=='True' for r in all_rows),
              checks=tally(all_rows,2.,9.))
    dump(dest/'checks.json',dict(summary=info,inputs=pins,files=hashes))
    for r in all_rows:
        if r['combined_check'] or (r['other_check'] and r['side_check']) or r['control_tic']:
            print(r['tic_id'],r['priority'],r['no_nss_solution'],r['blind_clocks'],
                  *(round(r[k],3) if r.get(k) is not None else '-' for k in ('masked_other_snr',
                        'both_sides_snr','fixed_delta','central_delta')),flush=True)
    print(info,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--parts',nargs='+',choices=tuple(BATCH))
    run(**vars(cli.parse_args()))

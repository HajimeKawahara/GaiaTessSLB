"""Join Gaia and shape checks to the exact pair of signed image maxima.

A row corresponds to one direction. The light-curve rank search and the
image search use the same sky data. The two p-values are conditional
checks on each individual source, not independent tests. Keep unmeasured
cases and very large photocenter masses in this record.
"""
import argparse
from collections import Counter
import math

from . import CAT,OUT,sha,dump
from .catalog import write
from .census import source

ORBIT=('constraint timing_checked free_chi2dof free_period free_i free_b free_e free_k valid_rv '
       'fixed_delta central_delta central_mass central_wd_ppm central_point_ppm fixed_mass fixed_b '
       'central_width fixed_duration strict_delta strict_converged').split()
PHOT=('adjusted_ppm adjusted_error adjusted_z adjusted_drop adjusted_away adj_joint_ppm adj_joint_error '
      'adj_joint_z adj_joint_drop touches coupled worst_leak').split()
SCALE=('attempts measured positive amplitude error z drop1 drop2 away chi2 masked '
       'near_pc4_lower_snr far_pc4_lower_snr near_pc4_lower_other far_pc4_lower_other').split()
PREVIOUS=('family_tail score season_score_tail clock9 red_repeat red_sides solo_repeat '
          'red_snr red_drop1 solo_pc4_snr solo_pc4_drop1 solo_pc4_amplitude solo_pc4_error').split()


def number(r,k,default=-math.inf):
    x=r.get(k)
    return float(x) if x not in ('',None) else default


def describe(out):
    def floor(*keys):
        return min(number(out,k) for k in keys)
    def atmost(key,limit):
        return 0.<=number(out,key)<=limit
    def peak(prefix):
        return (number(out,prefix+'z')>=3. and number(out,prefix+'drop1')>=2. and
                number(out,prefix+'away')>=2. and number(out,prefix+'measured')>=3.)
    out['tail01']=atmost('tail',.01)
    out['tail05']=atmost('tail',.05)
    out['held05']=atmost('score_tail',.05)
    out['held01']=atmost('score_tail',.01)
    checked=out['constraint']=='fixed_clock' and out['timing_checked']=='True'
    out['clock9']=checked and -1.e-4<=number(out,'fixed_delta')<=9.
    out['central9']=out['clock9'] and -1.e-4<=number(out,'central_delta')<=9.
    out['red_repeat']=peak('projected_')
    out['joint_repeat']=peak('separated_')
    out['stable_pair']=(number(out,'adjusted_z')>=3. and floor('adjusted_away','adjusted_drop')>=2.)
    sides=floor('projected_near_pc4_lower_snr','projected_far_pc4_lower_snr')
    out['sides1']=sides>=1.
    out['sides2']=sides>=2.
    out['consistent']=out['red_repeat'] and out['stable_pair'] and out['clock9']
    for k in ('central_point_ppm','central_wd_ppm'):
        if out.get(k) and number(out,k)>0 and out['projected_amplitude']:
            mu=number(out,'projected_amplitude')
            err=number(out,'projected_error')
            expected=number(out,k)
            out[k+'_ratio']=mu/expected
            out[k+'_excess']=(mu-1.25*expected)/err
    out['deep_reverse']=(number(out,'reverse_projected_z')>=5. and
                         number(out,'reverse_projected_amplitude')>2.*number(out,'projected_amplitude',math.inf))
    out['opposed']=(number(out,'reverse_adjusted_z')>=3. and number(out,'reverse_adjusted_drop')>=2.)


def records(preview,pins):
    def read(step,f):
        return source((OUT/'smoke'/step if preview else CAT)/f,pins)
    def join(step,f,keys=('test_id',)):
        parts=list(read(step,f))
        data={tuple(r[k] for k in keys):r for r in parts}
        assert len(parts)==len(data)
        return data
    ranks=join('rank_review','rank_review.csv',('source_id','sign'))
    stars=join('arc_scan','arc_stars.csv',('source_id',))
    peaks=join('arc_scan','arc_clocks.csv',('source_id','sign'))
    pairs=join('arc_pairs','arc_pairs.csv')
    astro=join('arc_orbits','arc_orbits.csv')
    shapes=join('arc_shapes','arc_shapes.csv.gz',('test_id','sample','mode'))
    assert len(ranks)==2*len(stars) and len(peaks)==len(astro)==len(pairs) and len(shapes)==4*len(peaks)
    for (sid,sign),rank in ranks.items():
        star=stars[sid,]
        # Retain both original signed maxima even when the image grid
        # has fewer than two usable cycles for every clock.
        row={k:rank[k] for k in ('source_id','tic_id','sign','control_tic','no_nss_solution','new_source',
                                 'sample','previous_selection','g_mag','flag_bits','bright_leverage','bright_nearest')}
        row.update({'rank_'+k:rank['rank_'+k if k in ('family_tail','score') else k] for k in ['test_id','period_days','center_btjd','duration_days',*PREVIOUS]})
        row.update(available=star['eligible'],files=star['files'],sectors=star['sectors'],seasons=star['seasons'])
        if star['eligible']!='True':
            assert (sid,sign) not in peaks
            yield row
            continue
        r=peaks[sid,sign]
        k=r['test_id']
        opp=peaks[sid,str(-int(sign))]
        m=opp['test_id']
        orbit=astro[k,]
        pair=pairs[k,]
        assert r['original']==rank['test_id'] and pair['reverse']==m
        assert all(orbit[name]==r[name] for name in ('sign','source_id','center_btjd','period_days','duration_days'))
        assert pair['sign']==sign
        row.update({i:r[i] for i in ('test_id prediction node period_days center_btjd duration_days width_factor '
                     'mahalanobis2 visits cycles measured median_shift old_cover z leave score ge trials tail '
                     'held_visits held_seasons held_z held_other comparison score_ge score_tail other_tail '
                     'target_ppm target_error target_z target_drop1 joint_ppm joint_error joint_z joint_drop1').split()})
        row.update({i:pair[i] for i in PHOT})
        row.update({i:orbit.get(i) for i in ORBIT})
        row.update({'reverse_'+i:opp[i] for i in ('test_id','period_days','center_btjd','duration_days','score','tail')})
        row.update({'reverse_'+i:pairs[m,][i] for i in ('adjusted_ppm','adjusted_error','adjusted_z','adjusted_drop')})
        for sample,start in [('full',''),('held','held_')]:
            for mode,key in [('projection','projected_'),('deblended','separated_')]:
                stats=shapes[k,sample,mode]
                assert stats['sign']==sign and stats['source_id']==sid
                row.update({start+key+field:stats.get(field) for field in SCALE})
        rev=shapes[m,'full','projection']
        row.update({'reverse_projected_'+name:rev[name] for name in ('amplitude','error','z','drop1')})
        describe(row)
        yield row


def run(smoke,preview):
    assert smoke or not preview
    pins={}
    data=list(records(preview,pins))
    dest=(OUT/'smoke' if smoke else OUT)/'arc_review'
    dest.mkdir(exist_ok=True,parents=True)
    out=(dest if smoke else CAT)/'arc_review.csv'
    write(out,data)
    counts=[]
    for group in ('all','reference','no_nss','new','other'):
        for direction in ('1','-1'):
            sub=[q for q in data if q['sign']==direction and
                 (group=='all' or (group=='reference' and q['control_tic']) or
                 (group=='no_nss' and q['no_nss_solution']=='True') or
                 (group=='new' and q['new_source']=='True') or (group=='other' and not q['control_tic']))]
            for threshold in (None,.05,.01,.001):
                def ok(r):
                    return threshold is None or number(r,'tail',math.inf)<=threshold
                usable=[r for r in sub if r['available']=='True' and ok(r)]
                metric=dict(group=group,sign=direction,maximum_tail=threshold,stars=len(sub),tested=len(usable))
                for k in ('clock9','central9','red_repeat','joint_repeat','stable_pair','sides1',
                          'sides2','held05','consistent','deep_reverse','opposed'):
                    metric[k]=sum(bool(r[k]) for r in usable)
                for k in ('central9','joint_repeat','sides1','sides2','held05','deep_reverse','opposed'):
                    metric['also_'+k]=sum(bool(r['consistent'] and r[k]) for r in usable)
                counts.append(metric)
    path=(dest if smoke else CAT)/'arc_counts.csv'
    write(path,counts)
    stats=dict(stars=len(data)//2,signs=len(data),groups=len(counts),available=Counter(r['available'] for r in data))
    dump(dest/'checks.json',dict(inputs=pins,summary=stats,files={out.name:sha(out),path.name:sha(path)}))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--smoke',action='store_true')
    run(**vars(cli.parse_args()))

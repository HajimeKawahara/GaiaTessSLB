"""Cross-check the two signed clocks on each of the 137 held-season maps.

Keep the search statistic, withheld predictions, astrometry, field maps,
time-filter diagnostics and independent photometry in different columns.
Blank fields denote unavailable data or unperformed checks. The four
references have their original identities and are excluded from the counts
for stars without NSS. This panel is conditional on either sign.
"""
import argparse

from . import CAT,OUT,dump,sha
from .catalog import write
from .census import source
from .pulse_review import transfer,GROUND

FIELDS=('source_id tic_id test_id control_tic no_nss_solution sign layer selection links '
        'period_days center_btjd duration_days cycles model expected impact measured positive '
        'ppm error z drop1 away ge trials tail eligible held_measured held_positive held_ppm '
        'held_error held_z held_drop1 held_away gain_tail rest_tail matching').split()
REVIEW=('sample g_mag flag_bits baseline scaled forecast two_events double_scale double_clean '
        'clock9 central9 red_repeat joint_repeat sides1 sides2 deep_reverse opposed group05 '
        'repeat_group_ge repeat_group_tail reverse_z reverse_ppm reverse_error reverse_test_id '
        'constraint timing_checked free_chi2dof valid_rv fixed_delta central_delta strict_delta '
        'central_mass central_wd_ppm central_point_ppm central_width '
        'projected_measured projected_positive projected_amplitude projected_error projected_z '
        'projected_drop1 projected_away projected_near_pc4_lower_snr projected_far_pc4_lower_snr '
        'separated_measured separated_positive separated_amplitude separated_error separated_z '
        'separated_drop1 separated_away held_projected_z held_separated_z').split()
SIZES='n ppm error z ge best_z radius east north fit_r90 fit_ge edge'.split()
ROBUST=('measured clipped high low minimum maximum plain_ppm plain_error plain_z clipped_ppm '
        'clipped_error clipped_z clipped_positive clipped_drop1 clipped_away persistent sensitive').split()
LOCAL='common_high quiet quiet_ppm quiet_error quiet_z quiet_positive quiet_drop1 quiet_away'.split()
CCD='available visits positive common_peak ppm error z drop'.split()
PHOT=('phase_id inside visits usable positive mean_ppm rise_tail dip_tail projection_tail '
      'rise_matched_tail dip_matched_tail projection_matched_tail').split()


def index(pins,fn,columns,select=None):
    data={}
    for r in source(CAT/fn,pins):
        if select and not select(r):
            continue
        key=tuple(r[k] for k in columns.split())
        assert key not in data,(fn,key)
        data[key]=r
    return data


def combined(pins):
    def get(name,fields,select=None):
        return index(pins,name+'.csv.gz',fields,select)
    clocks=get('held_location_clocks','test_id')
    reviews={}
    for group in ['opportunity','wd']:
        for k,r in get(group+'_review','test_id',lambda v:(v['test_id'],) in clocks).items():
            assert k not in reviews and clocks[k]['layer']==group
            reviews[k]=r
    assert set(clocks)==set(reviews)
    loc=get('held_location_summary','test_id mode')
    context=get('held_context_tests','test_id product')
    aperture=get('held_aperture_tests','test_id product')
    ensemble=get('held_ensemble_summary','test_id product')
    ccd=get('held_detector_summary','clock subset',lambda v:v['regression']=='trained')
    phase={}
    for q in source(CAT/'gaia_phase_links.csv.gz',pins):
        k=q['key'],
        if k in clocks:
            assert phase.setdefault(k,q['phase_id'])==q['phase_id']
    assert set(phase)==set(clocks)
    ids=set(phase.values())
    phot=get('gaia_phase_clocks','phase_id',lambda v:v['mask']=='strict' and v['phase_id'] in ids)
    links=get('ztf_held_links','key')
    tests=get('ztf_held_tests','clock')
    assert set(links)==set(clocks)
    for k,base in clocks.items():
        key=k[0]
        r={n:base[n] for n in FIELDS}
        review=reviews[k]
        assert all(review[n]==r[n] for n in ('source_id','tic_id','period_days','center_btjd','duration_days','sign'))
        transfer(r,review,'',REVIEW)
        r['season_screen']='forecast' in r['selection'].split()
        for name,prefix in [('original','map_'),('sky','background_')]:
            transfer(r,loc[key,name],prefix,SIZES)
        for name,prefix in [('projection','cl_'),('separate','sep_')]:
            transfer(r,context[key,name],prefix,ROBUST)
        for name in ('small','large','difference'):
            transfer(r,aperture.get((key,name)),name+'_',ROBUST)
        transfer(r,ensemble.get((key,'projection')),'comparisons_',LOCAL)
        for subset in ('all','quiet'):
            transfer(r,ccd.get((key,subset)),subset+'_',CCD)
        transfer(r,phot[phase[k],],'gaia_',PHOT)
        tid=links[k]['clock']
        z=tests[tid,]
        assert all(float(z[a])==float(r[b]) for a,b in [('period_days','period_days'),
                   ('center_btjd','center_btjd'),('width_days','duration_days')])
        transfer(r,z,'ztf_',['clock','raw_n','peers_n',*GROUND])
        yield r


def run(smoke):
    dest=(OUT/'smoke' if smoke else OUT)/'nss_follow'
    dest.mkdir(exist_ok=True,parents=True)
    pins={}
    data=list(combined(pins))
    files={}
    stats={}
    assert len(data)==274 and len({r['source_id'] for r in data})==137
    for key,sign in [('followup','1'),('reversals','-1')]:
        name='nss_'+key+'.csv'
        rows=sorted([q for q in data if q['sign']==sign],key=lambda v:int(v['source_id']))
        assert len(rows)==len({v['source_id'] for v in rows})==137
        selected=[r for r in rows if r['no_nss_solution']=='True']
        assert len(selected)==133 and sum(bool(r['control_tic']) for r in rows)==4
        info={k:sum(r[k]=='True' for r in selected) for k in ('baseline','scaled','forecast','double_scale',
                    'double_clean','cl_persistent','sep_persistent')}
        info.update(season_screen=sum(r['season_screen'] for r in selected),
                    detector=sum('all_visits' in r for r in selected),
                    gaia=sum(int(r['gaia_visits'] or 0)>0 for r in selected),
                    ztf=sum(int(r.get('ztf_peers_n') or 0)>0 for r in selected))
        stats[sign]=info
        path=(dest if smoke else CAT)/name
        write(path,rows)
        files[name]=sha(path)
    stats.update(stars=137,tests=len(data))
    dump(dest/'checks.json',dict(inputs=pins,files=files,summary=stats))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    run(**vars(cli.parse_args()))

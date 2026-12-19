"""Tabulate individual RV checks and preview the visually selected eccentric systems."""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import binned_statistic

from scripts.search.selection4_parent import OUT, read
from scripts.search.selection3_review import write_table
from scripts.common.pulse_search import PROCESSED

F = OUT/'followup'


def get(path):
    return json.loads(path.read_text())


def summarize():
    decisions = {r['source_id']: r['decision'] for r in read(F/'manual.csv')
                 if r['decision'] in ('hold', 'variable')}
    info=[]
    for file in F.glob('*/rv_phase_check.json'):
        r=get(file)
        sid=r['source_id']
        result=r['results']['valid']
        orbit=result['fixed_period']['theta']
        delta=result['foreground']['chi2']-result['free']['chi2']
        z=r['results']['status_zero']
        p=orbit[0]
        dt=(r['phot_t0']-orbit[4]+p/2)%p-p/2
        adjust=(OUT/'aperture_review'/'screen'/(sid+'.json')).is_file()
        b=OUT/'aperture_review' if adjust else OUT
        star=get(b/'targets'/(sid+'.json'))['match']
        summary=get((b/'screen' if adjust else OUT/'screen/targets')/(sid+'.json'))
        ev=summary['periodic'] if r['event_id'].endswith('_periodic') else next(
            t for t in summary['singles'] if t['event_id']==r['event_id'])
        a=ev['raw_repeat_summary']
        point=ev['geometry_amplitude_ppm_q005_q50_q995']
        info.append(dict(tic_id=r['tic_id'],gaia_dr4_source_id=sid,
            interpretation={'hold':'hold', 'variable':'heartbeat candidate'}.get(decisions.get(sid), 'low priority'),
            gaia_period_days=star['period_days'],gaia_eccentricity=star['eccentricity'],
            gaia_k1_kms=star['k1_kms'],m2_min_msun=star['m2_min_msun'],
            test_period_days=p,epoch_btjd=r['phot_t0'],test_width_hours=r['pulse_days']*24,
            cycles_with_fits=a['local_unique_cycles'],local_mean_ppm=a['local_mean_ppm'],
            point_lens_ppm_q995=point[-1] if point else None,valid_rvs=result['n'],rv_period_days=result['free']['theta'][0],
            offset_from_periastron_days=dt,rv_chi2=result['free']['chi2'],foreground_chi2=result['foreground']['chi2'],
            foreground_delta_chi2=delta,unflagged_delta_chi2=z['foreground']['chi2']-z['free']['chi2'],
            adjusted_sectors=adjust))
    info.sort(key=lambda v:(v['interpretation']=='hold',v['test_period_days']))
    write_table(F/'rv_checks.csv',info)
    return info


def plot(rows):
    fig,axes=plt.subplots(5,2,figsize=(10.8,10.1))
    fig.subplots_adjust(left=.083,right=.966,bottom=.107,top=.862,hspace=.73,wspace=.23)
    for ax,r in zip(axes.T.flat,rows):
        sid=r['gaia_dr4_source_id']
        p=r['test_period_days']
        b=OUT/'aperture_review' if r['adjusted_sectors'] else OUT
        local=b/'processed' if r['adjusted_sectors'] else PROCESSED
        star=get(b/'targets'/(sid+'.json'))
        curves=[]
        for k in star['coverage']['footprint_sectors']:
            rec=get(b/'sectors'/f'{sid}_s{int(k):04d}.json')
            if not rec['complete']:
                continue
            with np.load(local/(rec['sector']['label']+'.npz')) as d:
                y=d['flux']
                curves.append(np.array([((d['time']-r['epoch_btjd'])/p+.5)%1-.5,(y-np.nanmedian(y))*1e3]))
        x,y=np.hstack(curves)
        finite=np.isfinite(x+y)
        edges=np.linspace(-.22,.22,91)
        xbins=(edges[1:]+edges[:-1])/2
        ymed=binned_statistic(x[finite],y[finite],'median',bins=edges).statistic
        ax.axhline(0,color='#b6c1c4',lw=.8)
        ax.axvline(0,color='#d5dcde',lw=.8)
        ax.plot(xbins,ymed,'o-',lw=1.2,ms=2.8,color='#154c64')
        peri=-r['offset_from_periastron_days']/p
        if abs(peri)<.22:
            ax.axvline(peri,color='#c96a1f',lw=1.35,linestyle='--')
        ax.set_xlim(-.22,.22)
        ax.set_xticks([-.2,-.1,0,.1,.2])
        ax.set_title(f"TIC {r['tic_id']}     {p:.3f} d     e = {float(r['gaia_eccentricity']):.2f}",
                     fontsize=10,loc='left',weight='bold',color='#163342')
        ax.tick_params(labelsize=8)
        ax.spines[['right','top']].set_visible(False)
    fig.text(.082,.945,'Selection 4   /   Heartbeat candidates',fontsize=18,color='#163342',weight='bold')
    fig.text(.083,.909,'TESS medians in phase bins, before harmonic removal. Dashed lines mark periastron from the RV fit at the test period.',fontsize=9.3)
    fig.text(.021,.48,'Relative flux (ppt)',rotation=90,ha='center',va='center',fontsize=10)
    fig.text(.51,.059,'Orbital phase relative to the brightening',ha='center',fontsize=10)
    fig.text(.51,.022,'Selected examples only. A recurrent peak near periastron is suggestive of tidal variation.',ha='center',fontsize=9)
    fig.savefig(F/'heartbeat_candidates.png',dpi=150)
    plt.close(fig)


if __name__=='__main__':
    rows=summarize()
    plot([r for r in rows if r['interpretation']=='heartbeat candidate'])

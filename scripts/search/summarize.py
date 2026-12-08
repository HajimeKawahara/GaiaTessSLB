"""Combine geometry, observing coverage, and empirical sensitivity separately."""
import csv
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.special import erf
from scripts.search.rank_candidates import load_rows, draws
from scripts.common.pulse_search import ROOT, RESULTS, PROCESSED, BIN, write_csv


def coverage_mask(sample,t):
    p=sample['period'];t0=sample['t0']
    epoch=t0+np.ceil((t.min()-t0)/p)*p
    covered=np.ones(len(p),dtype=bool)
    for factor in [-.45,0.,.45]:
        test=epoch+factor*sample['duration']
        j=np.clip(np.searchsorted(t,test),1,len(t)-1)
        distance=np.minimum(abs(t[j]-test),abs(t[j-1]-test))
        covered&=distance<1.5*BIN
    return sample['usable']&covered


def main():
    raw={r['source_id']:r for r in load_rows()}
    ranked=[r for r in csv.DictReader((RESULTS/'ranked_candidates.csv').open()) if r['catalogue']!='control'][:24]
    matched={r['source_id']:r for r in csv.DictReader((RESULTS/'tess_matches.csv').open())}
    sectors=list(csv.DictReader((RESULTS/'searched_sectors.csv').open()))
    injections=list(csv.DictReader((RESULTS/'injection_recovery.csv').open()))
    vetted=list(csv.DictReader((RESULTS/'vetted_events.csv').open()))
    rows=[]
    for target in ranked:
        sid=target['source_id'];sample,_=draws(raw[sid])
        geom=float(np.mean(sample['impact']<1));random_geom=float(np.mean(sample['random_geometry']))
        row={**target,'gaia_geometry_fraction':geom,'isotropic_geometry_reference':random_geom,
             'geometry_enrichment':geom/random_geom}
        match=matched.get(sid,{})
        row.update({k:match.get(k,'') for k in ['tic_id','tmag','tic_match','available_lc_sectors','best_window_fraction']})
        searched=[s for s in sectors if s['source_id']==sid]
        union=np.zeros(len(sample['period']),dtype=bool)
        for sector in searched:
            label=f"tic{sector['tic_id']}_s{int(sector['sector']):04d}"
            with np.load(PROCESSED/f'{label}.npz') as data:union|=coverage_mask(sample,data['time'])
        covered=float(union.mean())
        row.update(searched_sectors=len(searched),geometry_and_sampled_window_fraction=covered,
                   window_fraction_given_usable_geometry=covered/float(sample['usable'].mean()))
        inj=[r for r in injections if r['source_id']==sid]
        for kind in ['wd_estimate','1000ppm']:
            tests=[r for r in inj if r['injection_kind']==kind]
            row[kind+'_injections']=len(tests)
            row[kind+'_recovered']=sum(int(r['recovered']) for r in tests)
        triggers=[r for r in vetted if r['source_id']==sid]
        row['positive_triggers_ge6']=len(triggers)
        row['surviving_slb_candidates']=sum(r['vetting']!='rejected' for r in triggers)
        row['status']=('unresolved TIC association' if not match else
                       'not searched: window fraction <= 0.01' if not searched else
                       'positive triggers rejected on visual inspection' if triggers else
                       'no positive trigger above threshold')
        rows.append(row)
    write_csv(RESULTS/'target_summary.csv',rows)
    control=json.loads((RESULTS/'control_validation.json').read_text())
    summary={'retrieval_date':'2026-12-06','gaia_orbits':2437,'main_orbits':2000,'supplementary_orbits':437,
             'main_query_top_2000_cap_reached':True,'ranked_noncontrol_targets':250,'tic_attempts':24,
             'tic_matches':len(matched),'targets_searched':len(set(s['source_id'] for s in sectors)),
             'sectors_searched':len(sectors),'positive_triggers_ge6':len(vetted),
             'surviving_slb_candidates':sum(r['vetting']!='rejected' for r in vetted),
             'selected_geometry_median':float(np.median([r['gaia_geometry_fraction'] for r in rows])),
             'selected_isotropic_geometry_median':float(np.median([r['isotropic_geometry_reference'] for r in rows])),
             'selected_geometry_enrichment_median':float(np.median([r['geometry_enrichment'] for r in rows])),
             'selected_geometry_range':[min(r['gaia_geometry_fraction'] for r in rows),max(r['gaia_geometry_fraction'] for r in rows)],
             'injections':{kind:{'trials':sum(r['injection_kind']==kind for r in injections),
                  'recovered':sum(int(r['recovered']) for r in injections if r['injection_kind']==kind)} for kind in ['wd_estimate','1000ppm']},
             'control_forced_local_snr':[c['forced_fit']['local_snr'] for c in control],
             'control_blind_recovered_at_score6':False}
    (RESULTS/'pilot_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    # Scientific, exportable diagnostic: geometry boost and actual search bottlenecks.
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
    sig=np.geomspace(.03,5,300)
    for probability in [.001,.005]:
        tolerance=np.degrees(np.arcsin(probability))
        axes[0].plot(sig,100*erf(tolerance/(np.sqrt(2)*sig)),label=f'Isotropic geometry: {100*probability:g}%')
        axes[0].axhline(100*probability,ls=':',color='0.5',lw=.8)
    axes[0].set(xscale='log',xlabel='Inclination uncertainty (degrees)',ylabel='Geometric transit probability (%)',
                title='Centered at i = 90 degrees; Gaussian errors',ylim=(0,102))
    axes[0].legend(fontsize=8);axes[0].grid(alpha=.2)
    geom=np.array([r['gaia_geometry_fraction'] for r in rows]);window=np.array([r['geometry_and_sampled_window_fraction'] for r in rows])
    order=np.argsort(geom)[::-1];x=np.arange(len(rows))
    axes[1].bar(x,geom[order]*100,label='Geometric alignment',color='0.8')
    axes[1].bar(x,window[order]*100,label='Geometry + sampled TESS window',color='C0')
    axes[1].set(xlabel='24 pilot targets, sorted by geometry',ylabel='Conditional draw fraction (%)',
                title='Dark-companion and two-conjunction assumptions',ylim=(0,102),xticks=[])
    axes[1].legend(fontsize=8)
    fig.savefig(RESULTS/'plots/geometry_and_coverage.png',dpi=170);plt.close(fig)
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()

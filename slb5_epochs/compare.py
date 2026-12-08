"""Compare controlled refits with the retained catalogue fit and Zenodo products."""
import csv
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator,FormatStrFormatter
from .data import OUT,BASE,save


PARAMS=['period','m1','r1','m2','rwd_solar','t2','K_kms','secondary_depth_ppm','e']
UNITS=['d','Msun','Rsun','Msun','Rsun','K','km/s','ppm','']


def width(v):return (v['minus']+v['plus'])/2


def main():
    old={}
    path=BASE/'joint_model/nuts_gpu_analysis/posterior_summary_mirror_mixture.csv'
    for r in csv.DictReader(path.open()):
        name={'eccentricity':'e','secondary_full_depth_ppm':'secondary_depth_ppm'}.get(r['parameter'],r['parameter'])
        values={k:float(v) for k,v in r.items() if k!='parameter'}
        old[name]={**values,'minus':values['median']-values['q16'],'plus':values['q84']-values['median']}
    records={'old_catalogue_BB':old}
    for name in ['old_BB','full_DA']:
        a=json.loads((OUT/name/'analysis.json').read_text());assert a['status']=='complete'
        records[name]=a['posterior']
    bb=json.loads((OUT/'sensitivity/full_BB_transport.json').read_text())
    assert bb['diagnostics']['acceptable'], 'BB transported posterior needs further sampling'
    records['full_BB']=bb['posterior']
    archive=json.loads((BASE/'joint_model/zenodo_comparison/comparison.json').read_text())
    mapping=dict(M_WD='m2',R_WD='rwd_solar',T_WD='t2',M_primary='m1',R_primary='r1',period='period',K_primary='K_kms',occultation_depth_intrinsic='secondary_depth_intrinsic_ppm')
    literature={mapping[r['quantity']]:r for r in archive['rows'] if r['solution']=='Aryg_joint_C0' and r['quantity'] in mapping}
    records['Aryg_joint_C0']=literature
    rows=[]
    for name,record in records.items():
        for key,unit in zip(PARAMS,UNITS):
            if key not in record:continue
            v=record[key];rows.append(dict(case=name,parameter=key,unit=unit,median=v['median'],minus=v['minus'],plus=v['plus'],half_68_width=width(v)))
    with (OUT/'refit_comparison.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    comparison={}
    for key in PARAMS:
        if key not in old:continue
        comparison[key]=dict(old_catalogue_half68=width(old[key]),old_windows_epoch_half68=width(records['old_BB'][key]),
            full_windows_epoch_BB_half68=width(records['full_BB'][key]),full_windows_epoch_DA_half68=width(records['full_DA'][key]),
            epoch_astrometry_width_ratio=width(records['old_BB'][key])/width(old[key]),
            additional_TESS_width_ratio=width(records['full_BB'][key])/width(records['old_BB'][key]))
    paired={}
    with np.load(OUT/'full_DA/nuts_gpu_samples.npz') as src:
        source_t=src['t2'].ravel()
        first,second=src['m1'].ravel(),src['m2'].ravel()
        correlation=float(np.corrcoef(first,second)[0,1])
        slope=2*np.median(second)/(3*np.median(first)+np.median(second))
        mass_degeneracy=dict(mass_function_derivative_dM2_dM1=float(slope),
            posterior_linear_regression_slope=float(np.cov(first,second)[0,1]/np.var(first,ddof=1)),
            posterior_M1_sd=float(np.std(first)),posterior_M2_sd=float(np.std(second)),
            M2_linear_residual_sd=float(np.std(second)*np.sqrt(1-correlation**2)),
            illustrative_M2_error_from_M1_sigma_0p156=float(slope*.156),
            illustrative_M2_error_from_M1_sigma_0p060=float(slope*.060),
            scope='At fixed RV mass function, dM2/dM1=2M2/(3M1+M2). The posterior regression is descriptive covariance, not a causal variance partition.')
    for kind in ['BB','He']:
        with np.load(OUT/'sensitivity'/f'{kind}_transport_checks.npz') as a:
            delta=source_t-a['temp'];paired[kind]=dict(median=float(np.median(delta)),q16=float(np.quantile(delta,.16)),q84=float(np.quantile(delta,.84)))
    result=dict(cases=records,width_comparison=comparison,paired_DA_minus_alternative_temperature_K=paired,
        m1_m2_correlation=correlation,mass_degeneracy=mass_degeneracy,
        comparison_scope='Old catalogue solution includes the saved inclination-reflection importance mixture. New epoch fits marginalize both signs directly. BB full-data results use verified temperature transport and complete likelihood reweighting. Half-68 widths are marginal statistical intervals, conditional on the stated priors.',
        literature_scope='Aryg C_broad / C0 joint posterior; distinct from its DA atmosphere Monte Carlo table. Different stellar priors, FEROS velocities, SED-based stellar flux and photometric reductions prevent assigning every precision difference to TESS coverage.',
        atmosphere_scope='DA companion spectra are the physical baseline; blackbody and pure-He spectra are sensitivity cases. The primary spectrum remains a blackbody with original TIC priors. CK04 checks isolate that approximation; no empirical SED likelihood added. Same CO thick-H cooling relation retained for the isolated He spectral test.')
    save(OUT/'refit_comparison.json',result)
    names=['old_catalogue_BB','old_BB','full_BB','full_DA','Aryg_joint_C0']
    labels=['Previous catalogue / BB','Epochs, old TESS / BB','Epochs, full TESS / BB','Epochs, full TESS / DA','Aryg C0 (different priors)']
    fig,axes=plt.subplots(1,4,figsize=(13,4.5),sharey=True)
    for ax,key,label,scale,offset in zip(axes,['period','m2','rwd_solar','t2'],
        ['Period − 79.603 d [s]',r'WD mass [$M_\odot$]',r'WD radius [$R_\odot$]','WD temperature [K]'],[86400,1,1,1],[79.603,0,0,0]):
        for j,name in enumerate(names):
            if key not in records[name]:continue
            v=records[name][key]
            ax.errorbar((v['median']-offset)*scale,j,xerr=np.array([[v['minus']],[v['plus']]])*scale,fmt='o',ms=4,capsize=2,color=plt.cm.tab10(j))
        ax.set_xlabel(label);ax.grid(axis='x',alpha=.2)
        if key=='rwd_solar':
            ax.xaxis.set_major_locator(MaxNLocator(3))
            ax.xaxis.set_major_formatter(FormatStrFormatter('%.4f'))
    axes[0].set_yticks(range(len(names)),labels);axes[0].invert_yaxis();fig.tight_layout()
    fig.savefig(OUT/'refit_comparison.png',dpi=180);fig.savefig(OUT/'refit_comparison.pdf');plt.close(fig)
    print(json.dumps(dict(width_comparison=comparison,paired_temperature=paired,mass_correlation=correlation),indent=2))


if __name__=='__main__':main()

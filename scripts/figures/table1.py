"""Generate the retained three-model parameter table from saved posteriors."""
import csv
import json
from pathlib import Path
import numpy as np
from slb5_epochs.data import ROOT, OUT as FIT, save, sha

SLB6 = ROOT/'results/compact_pilot_20261207/tic382044802'
DISPLAY = ROOT/'results/doc_slb6_slb5_20261208'
REFERENCE = ROOT/'data/reference/doc_slb6_20261208'
SECONDARY = ROOT/'results/runs/slb6_secondary_DA_v4_20261208'
COOLING = ROOT/'results/followup/wd_cooling_age_20261209/cooling_age_summary.json'

def q(values):
    a=np.quantile(values,[.16,.5,.84]);return dict(median=float(a[1]),minus=float(a[1]-a[0]),plus=float(a[2]-a[1]))


def tex(v,decimals):
    med=f"{v['median']:.{decimals}f}";plus=f"{v['plus']:.{decimals}f}";minus=f"{v['minus']:.{decimals}f}"
    return '$'+(med+r'\pm'+plus if plus==minus else med+'^{+'+plus+'}_{-'+minus+'}')+'$'


def slb6_summary(path):
    a=json.loads(path.read_text());return {r['parameter']:dict(median=r['median'],minus=r['median']-r['p16'],plus=r['p84']-r['median']) for r in a['parameters']+a['derived']}


def secondary_summary():
    extra=json.loads((SECONDARY/'manuscript_numbers.json').read_text())
    for name,digest in {**extra['input_sha256'],**extra['source_sha256']}.items():
        assert sha(ROOT/name)==digest, name
    posterior=json.loads((SECONDARY/'analysis.json').read_text())['posterior']
    return {k:{field:v[field] for field in ['median','minus','plus']}
            for k,v in {**posterior,**extra['posterior']}.items()}


def generate(outdir):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    previous = json.loads((REFERENCE/'tables/tic382044802_wd_ns_provenance.json').read_text())
    kept = {r['parameter']:r for r in previous['rows']}
    wdpath=SECONDARY/'analysis.json'
    nspath=SLB6/'joint_primary_epochs_ns/analysis/analysis.json'
    summaries=[secondary_summary(),slb6_summary(nspath),json.loads((FIT/'full_DA/analysis.json').read_text())['posterior']]
    sample_paths=[SECONDARY/'nuts_gpu_samples.npz',
                  SLB6/'joint_primary_epochs_ns/nuts_gpu_ns_samples.npz',FIT/'full_DA/nuts_gpu_samples.npz']
    cooling=json.loads(COOLING.read_text())
    assert cooling['validation']['passed']
    for j,target in [(0,'SLB6'),(2,'SLB5')]:
        assert cooling['inputs_sha256'][str(sample_paths[j].relative_to(ROOT))]==sha(sample_paths[j])
        age=cooling['targets'][target]['cooling_age_Gyr']
        summaries[j]['cooling_age_Gyr']=dict(median=age['median'],minus=age['median']-age['p16'],plus=age['p84']-age['median'])
    for s,path in zip(summaries,sample_paths):
        with np.load(path) as a:
            s['distance_pc']=q(1000/a['parallax']);s['absolute_tilt_from_edge_on_deg']=q(np.degrees(np.arcsin(abs(a['cosi']))))
    with np.load(DISPLAY/'slb5_derived_for_table.npz') as a:
        summaries[2]['primary_peak_10min_ppm']=q(a['primary_peak_10min_ppm'])
        for key in ['distance_pc','absolute_tilt_from_edge_on_deg']:
            for field,value in q(a[key]).items():np.testing.assert_allclose(summaries[2][key][field],value,atol=1e-12,rtol=0)
    config=[('period',r'$P$ (d)',6),('m1',r'$M_1$ ($\Msun$)',3),('r1',r'$R_1$ ($\Rsun$)',3),
        ('t1',r'$T_1$ (K)',0),('m2',r'$M_2$ ($\Msun$)',3),('rwd_solar',r'$R_2$ ($\Rsun$)',5),
        ('t2',r'$T_2$ (K)',0),('cooling_age_Gyr',r'$t_{\rm cool}$ (Gyr)',2),
        ('e',r'$e$',4),('K_kms',r'$K_1$ (km\,s$^{-1}$)',3),
        ('gamma',r'$\gamma$ (km\,s$^{-1}$)',3),('absolute_tilt_from_edge_on_deg',r'$|i-90^\circ|$ (deg)',3),
        ('a_au',r'$a$ (au)',4),('parallax',r'$\varpi$ (mas)',3),('distance_pc',r'$d$ (pc)',2),
        ('primary_peak_10min_ppm','Primary peak (ppm)',0),('secondary_depth_ppm','Secondary depth (ppm)',0)]
    rows=[];body=[]
    for key,label,decimals in config:
        values=[];cells=[]
        for j,s in enumerate(summaries):
            missing=j==1 and key in ['t1','t2','secondary_depth_ppm','rwd_solar','cooling_age_Gyr']
            value=None if missing else s[key];values.append(value)
            cell='' if missing else tex(value,decimals)
            if missing and key=='cooling_age_Gyr':cell=r'$\ldots$'
            if j==1 and key in kept:cell=kept[key]['ns_tex']
            cells.append(cell)
        body.append(label+' & '+' & '.join(cells)+r' \\')
        rows.append(dict(parameter=key,label_tex=label,slb6_wd_tex=cells[0],slb6_ns_tex=cells[1],slb5_wd_tex=cells[2],
                         slb6_wd=values[0],slb6_ns=values[1],slb5_wd=values[2]))
    cat6=next(r for r in csv.DictReader((SLB6.parent/'gaia_parameters.csv').open()) if r['source_id']=='4763604543604790272')
    star5=json.loads((ROOT/'results/full_sample/candidate_272090787/star_parameters.json').read_text())
    tic6=json.loads((ROOT/'data/raw/mast/tic_4763604543604790272.json').read_text())['data'][0]
    catalog=[dict(parameter='gaia_source_id',label_tex=r'\gaia\ source ID',slb6='4763604543604790272',slb5='5213080743808714112'),
        dict(parameter='primary_class',label_tex='Primary class (approx.)',slb6='F-type dwarf',slb5='G-type dwarf'),
        dict(parameter='G_mag',label_tex=r'$G$ (mag)',slb6=f"{float(cat6['phot_g_mean_mag']):.3f}",slb5=f"{star5['gaia']['phot_g_mean_mag']:.3f}"),
        dict(parameter='T_mag',label_tex=r'$T$ (mag)',slb6=f"{tic6['Tmag']:.3f}",slb5=f"{star5['tic']['Tmag']:.3f}")]
    head=r'''\begin{table*}[tp]
\centering
\caption{System properties and selected joint-fit parameters for SLB6 and SLB5. Posterior values are medians with 16--84\% intervals. Subscripts 1 and 2 denote the luminous star and compact companion, respectively.}
\label{tab:tic382044802-joint-fit}
\small
\begin{tabular}{lccc}
\toprule
 & \multicolumn{2}{c}{TIC~382044802 (SLB6)} & TIC~272090787 (SLB5) \\
\cmidrule(lr){2-3}\cmidrule(lr){4-4}
Quantity & WD+MS & NS+MS & WD+MS \\
\midrule
\multicolumn{4}{l}{\textit{Catalogue properties}} \\
'''
    catalog_tex='\n'.join(r['label_tex']+r' & \multicolumn{2}{c}{'+r['slb6']+'} & '+r['slb5']+r' \\' for r in catalog)
    tail=r'''
\bottomrule
\end{tabular}
\par\smallskip
\parbox{0.98\textwidth}{\footnotesize\textit{Notes.} $G$ and $T$ are the catalogue \gaia\ and TIC magnitudes. The F/G classes are approximate temperature-based descriptions, consistent with the dwarf sequence of \citet{PecautMamajek2013}; no measured MK subtype is assigned. The orbital semimajor axis $a$ is the relative separation, and $d=1000/\varpi$ is evaluated for each joint-fit draw with $\varpi$ in mas. The inclination is reported as its absolute offset from edge-on because both signs of $\cos i$ are retained. Temperatures and secondary depth are left blank for the SLB6 NS+MS model; the primary temperatures remain dominated by their catalogue priors. WD radii follow the adopted CO-core, thick-H cooling relation. WD cooling ages $t_{\rm cool}$ use the same tracks and exclude progenitor lifetimes. The NS-radius ellipsis denotes neglected occultation, not a measured zero radius. Primary peaks are averaged over a 10-minute exposure.}
\end{table*}'''
    table=head+catalog_tex+'\n'+r'\midrule'+'\n'+r'\multicolumn{4}{l}{\textit{Joint fit and derived quantities}} \\'+'\n'+'\n'.join(body)+tail
    (outdir/'joint_system_parameters.tex').write_text(table+'\n')
    fields = ['parameter','label_tex','slb6_wd_tex','slb6_ns_tex','slb5_wd_tex']
    with (outdir/'joint_system_parameters.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        for row in catalog:
            writer.writerow(dict(parameter=row['parameter'],label_tex=row['label_tex'],
                slb6_wd_tex=row['slb6'],slb6_ns_tex=row['slb6'],slb5_wd_tex=row['slb5']))
        writer.writerows({k:row[k] for k in fields} for row in rows)
    sources = [wdpath,nspath,FIT/'full_DA/analysis.json',*sample_paths,SECONDARY/'manuscript_numbers.json',COOLING,
        DISPLAY/'slb5_derived_for_table.npz',REFERENCE/'tables/tic382044802_wd_ns_provenance.json',
        SLB6.parent/'gaia_parameters.csv',ROOT/'data/raw/mast/tic_4763604543604790272.json',
        ROOT/'results/full_sample/candidate_272090787/star_parameters.json']
    save(outdir/'joint_system_parameters.json',dict(table='Table 1',
        columns=['SLB6 WD+MS','SLB6 NS+MS','SLB5 DA WD+MS'],rows=rows,catalogue_rows=catalog,
        input_sha256={str(p.relative_to(ROOT)):sha(p) for p in sources},source_sha256=sha(__file__),
        formatting_reference='Update SLB6 WD from the secondary-inclusive DA posterior and add derived WD cooling ages; preserve all other SLB6 NS, SLB5 and catalogue cells.'))
    expected = list(csv.DictReader((REFERENCE/'tables/joint_system_parameters.csv').open()))
    actual = list(csv.DictReader((outdir/'joint_system_parameters.csv').open()))
    previous_rows=[r for r in actual if r['parameter']!='cooling_age_Gyr']
    assert len(actual)==len(expected)+1 and len(previous_rows)==len(expected)
    for a,b in zip(previous_rows,expected):
        assert {k:v for k,v in a.items() if k!='slb6_wd_tex'} == {k:v for k,v in b.items() if k!='slb6_wd_tex'}
        if a['parameter'] in [r['parameter'] for r in catalog]:assert a==b

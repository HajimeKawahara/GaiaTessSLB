"""Generate manuscript Figure 4 from the adopted SLB6/SLB5 WD posteriors."""
import csv
import json
from pathlib import Path
import numpy as np
from slb5_epochs.data import ROOT,OUT as FIT,save,sha
from .table1 import q
SLB6=ROOT/'results/compact_pilot_20261207/tic382044802'


def generate(outdir):
    import scripts.figures.plot_slc6_period_mass as plot
    source=SLB6/'period_mass_comparison/plotted_systems.csv'
    rows=list(csv.DictReader(source.open()));points=[]
    numeric=['mwd_msun','mms_msun','period_days','eccentricity','periastron_equivalent_period_days',
             'mwd_error_minus','mwd_error_plus','period_error_minus','period_error_plus','ra_deg','dec_deg']
    for row in rows:
        point=dict(row)
        for key in numeric:point[key]=float(row[key]) if row[key] else None
        point['catalogue_index']=int(row['catalogue_index']) if row['catalogue_index'] else None
        points.append(point)
    wd, _ = plot.target_point()
    retained_wd = next(p for p in points if p['name'] == 'TIC 382044802')
    for key in numeric:
        np.testing.assert_allclose(retained_wd[key], wd[key], atol=1e-12, rtol=0)
    oldpoints=[dict(p) for p in points];point=next(p for p in points if p['name']=='TIC 272090787')
    analysis=json.loads((FIT/'full_DA/analysis.json').read_text());post=analysis['posterior']
    assert sha(FIT/'full_DA/nuts_gpu_samples.npz') == analysis['samples_sha256']
    with np.load(FIT/'full_DA/nuts_gpu_samples.npz') as a:per=q(a['period']*(1-np.hypot(a['h'],a['k']))**1.5)
    point.update(mwd_msun=post['m2']['median'],mms_msun=post['m1']['median'],period_days=post['period']['median'],
        eccentricity=post['e']['median'],periastron_equivalent_period_days=per['median'],
        mwd_error_minus=post['m2']['minus'],mwd_error_plus=post['m2']['plus'],
        period_error_minus=post['period']['minus'],period_error_plus=post['period']['plus'],
        references='results/full_sample/candidate_272090787/epoch_refit_20261208/full_DA/analysis.json',
        origin='Full TESS primary + secondary, Gaia epoch RV and AL, DA WD atmosphere',
        notes='SLB5; updated 2026-12-08 epoch posterior, original TIC priors and thick-H CO cooling relation.')
    assert len(points)==3453
    assert all(a==b for a,b in zip(points,oldpoints) if a['name']!='TIC 272090787')
    destination=Path(outdir);destination.mkdir(parents=True,exist_ok=True);plot.OUT=destination;plot.draw(points)
    with (destination/'slb_comparison.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(points[0]),lineterminator='\n');writer.writeheader()
        writer.writerows(p for p in points if p['class'] in ['This work','Self-lensing WD + MS'])
    with (destination/'plotted_systems.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(points[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(points)
    inputs=[source,FIT/'full_DA/analysis.json',FIT/'full_DA/nuts_gpu_samples.npz',
        SLB6/'joint_primary_epochs/nuts_gpu_primary_epochs_final_samples.npz',
        SLB6/'joint_primary_epochs/nuts_gpu_primary_epochs_final_analysis/analysis.json',
        ROOT/'data/raw/wdms_period_mass_20261207/slb_literature_updates.json']
    save(destination/'provenance.json',dict(figure='Figure 4',
        model='SLB6 WD+MS and SLB5 full_DA WD+MS; compact-object mass on the horizontal axis.',
        background='Frozen comparison sample and reference curves from the adopted diagram.',
        target=point,input_sha256={str(p.relative_to(ROOT)):sha(p) for p in inputs},
        source_sha256={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),Path(plot.__file__),Path(plot.old.__file__)]},
        checks=dict(plotted_rows=len(points),other_3452_rows_unchanged=True,
                    slb6_matches_adopted_wd_posterior=True,slb5_samples_hash_matches=True),
        outputs_sha256={p.name:sha(p) for p in destination.iterdir() if p.suffix in ['.pdf','.png','.csv']}))

"""Audit and load calibrated TESS event windows plus Gaia epoch RV/AL data."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.time import Time
from joint_slb.data import load_data as old_data, _native, _bin, _sigma

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'results/full_sample/candidate_272090787'
OUT = BASE/'epoch_refit_20261208'
RAW = ROOT/'data/raw/slb5_refit_20261208'
SID = '5213080743808714112'
TREF = 1488.7621670007884 + 16*79.60339182785012


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    def convert(x):
        if isinstance(x, np.ndarray): return x.tolist()
        if isinstance(x, np.generic): return x.item()
        raise TypeError(type(x).__name__)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, default=convert, allow_nan=False)+'\n')


def load_data(full=True, write=False):
    old = old_data(write_manifest=False)
    phot = old['phot'].copy()
    files = {r['path']:r['sha256'] for r in old['manifest']['selected']}
    for r in old['manifest']['input_files'].values(): files[r['path']] = r['sha256']
    eph = old['manifest']['selection_ephemeris']; period, epoch = eph['period_days'], eph['epoch_btjd']
    audit = []
    # Select one pipeline per exposure. QLP is used only where no PDCSAP exists.
    for sector in [87,88,90,93,94,97]:
        name = f'hlsp_qlp_tess_ffi_s{sector:04d}-0000000272090787_tess_v01_llc.fits'
        path = (ROOT/'data/raw/lightcurves'/name) if sector==97 else RAW/name
        row = dict(path=str(path.relative_to(ROOT)), provenance='QLP')
        t,f,_,cadence,meta = _native(row)
        assert meta['column']=='SYS_RM_FLUX'
        assert np.all(np.diff(t)>0), 'Duplicate or unsorted QLP exposures'
        files[row['path']] = sha(path)
        with fits.open(path) as hd:
            rawtime = np.asarray(hd[1].data['TIME'],float)
            quality = np.asarray(hd[1].data['QUALITY'])
            assert hd[1].header['TIMESYS']=='TDB'
        for kind,shift in [('primary',0.),('secondary',.5)]:
            for cycle in range(int(np.floor((np.nanmin(rawtime)-epoch)/period-shift)),
                               int(np.ceil((np.nanmax(rawtime)-epoch)/period-shift))+1):
                center = epoch+(cycle+shift)*period
                raw_window = abs(rawtime-center)<1
                if raw_window.sum()<30: continue
                chosen = abs(t-center)<1
                tt,ff = t[chosen],f[chosen]
                inside = abs(tt-center)<.14
                before,after = int(np.sum(tt<center-.25)),int(np.sum(tt>center+.25))
                record = dict(sector=sector,kind=kind,cycle=cycle,center=center,
                              raw_window=int(raw_window.sum()),quality_zero=int(chosen.sum()),
                              central_count=int(inside.sum()),baseline_before=before,baseline_after=after,
                              central_gap_days=float(np.diff(tt[inside]).max(initial=0)),path=row['path'])
                usable = (inside.sum()>=.6*.28/cadence and
                          np.diff(tt[inside]).max(initial=0)<=max(.04,2.5*cadence) and
                          before+after>=100)
                record['selected'] = bool(usable)
                record['reason'] = ('Complete event; local quadratic baseline marginalized, including asymmetric coverage.'
                                    if usable else 'Insufficient quality-zero central-event coverage; no flux-based rejection.')
                if usable:
                    outside = abs(tt-center)>.25
                    consecutive = (np.diff(tt)<1.5*cadence)&outside[:-1]&outside[1:]
                    assert consecutive.sum()>50
                    # SYS_RM_FLUX has no corresponding native error column. Estimate
                    # white noise from adjacent OUTSIDE-event differences, not its
                    # raw variability or the error of the detrended DET_FLUX product.
                    noise = _sigma(np.diff(ff)[consecutive])/np.sqrt(2)
                    assert np.isfinite(noise) and noise>0
                    bt,bf,be,exposure,counts = _bin(tt,ff,np.full(len(tt),noise),cadence,10.)
                    record.update(points=len(bt),native_white_noise_ppm=noise*1e6,
                                  noise_difference_pairs=int(consecutive.sum()))
                    if full:
                        phot.append(dict(time=bt,flux=bf,error=be,exposure=exposure,
                            native_count=counts.astype(int),sector=sector,kind=kind,cycle=cycle,
                            center=center,provenance='QLP',path=row['path'],**meta))
                audit.append(record)
    phot.sort(key=lambda r:r['center'])
    rv = {k:old['rv'][k] for k in ['time','velocity','error']}
    afpath = BASE/'epoch_astrometry/epoch_astrometry_af.csv'
    rows = list(csv.DictReader(afpath.open()))
    assert len({(r['transit_id'],r['ccd']) for r in rows})==len(rows)
    ids,ix = np.unique([r['transit_id'] for r in rows],return_inverse=True)
    ast = {key:np.array([float(r[col]) for r in rows]) for key,col in
           [('time','btjd_tdb'),('al','centroid_pos_al_mas'),('error','centroid_pos_error_al_mas'),
            ('theta_deg','scan_pos_angle_deg'),('parallax_factor','parallax_factor_al'),('colour_factor','colour_factor_al')]}
    ns = np.array([int(r['obs_time_tcb_ns_since_j2010']) for r in rows],dtype=np.int64)
    days,remainder = np.divmod(ns,86400000000000)
    corr = np.array([float(r['obs_time_bary_corr_ns']) for r in rows])
    bary = Time(2455197.5+days,(remainder+corr)/86400e9,format='jd',scale='tcb')
    np.testing.assert_allclose(ast['time'],bary.tdb.jd-2457000,atol=1e-9,rtol=0)
    ast.update(transit_index=ix,transit_ids=ids,years_from_ref=(bary.tcb.jd-2457936.875)/365.25)
    ecsv = BASE/'epoch_astrometry/epoch_astrometry.ecsv'
    tab = Table.read(ecsv)
    for k,col in [('nu_eff_sigma','nu_eff_error'),('ra0_deg','ra0'),('dec0_deg','dec0')]:ast[k]=float(tab[col][0])
    catpath = ROOT/'data/raw/full_main_assembled.csv'
    cat = next(r for r in csv.DictReader(catpath.open()) if r['source_id']==SID)
    cat['tentative_parallax_bias'] = old['gaia']['parallax_bias_mas']
    s=old['star']['tic']; star=dict(mass=s['mass'],radius=s['rad'],teff=s['Teff'])
    star['prior_sigma']=[max(.15*s['mass'],s['e_mass']),max(.15*s['rad'],s['e_rad']),max(200.,s['e_Teff'])]
    for p in [afpath,ecsv,catpath,ROOT/'data/raw/wd_model/tess_response.xml',ROOT/'data/raw/wd_model/gaia_g_response.xml',
              *sorted((ROOT/'data/raw/wd_model').glob('seq_*_thick.txt')),RAW/'grid_ir.tar',RAW/'he-grid_v3.tar']:
        files[str(p.relative_to(ROOT))]=sha(p)
    manifest = dict(target='SLB5 / TIC 272090787',source_id=SID,full_tess=full,
        selection_ephemeris=eph,reference_btjd=TREF,bin_minutes=10.,half_window_days=1.,
        events=[{k:r[k] for k in ['sector','kind','cycle','center','provenance','path']}|{'points':len(r['time'])} for r in phot],
        phot_points=sum(len(e['time']) for e in phot),primary_events=sum(e['kind']=='primary' for e in phot),
        secondary_events=sum(e['kind']=='secondary' for e in phot),rv_points=len(rv['time']),
        astrometry_ccds=len(rows),astrometry_transits=len(ids),qlp_coverage=audit,
        earlier_pdcsap_exclusions=[r for r in old['manifest']['excluded'] if r['sector']<80],
        files=files,star=star,
        likelihood='TESS primary + secondary, Gaia epoch RV and epoch AF AL. Catalogue orbit and parallax likelihood replaced, not added. No SED likelihood.',
        photometry='Original 12 PDCSAP windows exactly retained. QLP SYS_RM_FLUX, QUALITY=0, one product/exposure, no in-event clipping. S88 asymmetric baseline is marginalized rather than pre-normalized.',
        qlp_uncertainties='White noise from adjacent out-of-event differences, propagated through bins; log error scale N(0,0.10), separate QLP OU amplitude/timescale, and common QLP signal scale log N(0,0.10) inferred. The 10% amplitude calibration is an explicit sensitivity assumption.',
        astrometry='Formal AL errors + inferred white and transit common-mode noise; no automatic addition of single-star AGIS excess noise. TCB to TDB with one barycentric correction.',
        stellar_priors='Same independent TIC Gaussian priors with 15% mass/radius and 200 K temperature floors as the previous analysis.')
    if write:
        save(OUT/('full_input_manifest.json' if full else 'old_windows_input_manifest.json'),manifest)
        save(OUT/'coverage/qlp_events.json',audit)
    return dict(phot=phot,rv=rv,ast=ast,star=star,catalogue=cat,manifest=manifest,old=old)


if __name__=='__main__':
    data=load_data(write=True)
    print(json.dumps({k:data['manifest'][k] for k in ['primary_events','secondary_events','phot_points','rv_points','astrometry_ccds','astrometry_transits']},indent=2))

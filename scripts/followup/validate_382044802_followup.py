"""Check numerical conventions and saved inputs for the observational follow-up."""
from pathlib import Path
import hashlib
import json
import platform
import argparse
from datetime import datetime, timezone
import numpy as np
from astropy.io import fits
from astropy.io.votable import parse
from scipy.constants import h, c, k
from scripts.followup.inspect_382044802_sed import Photosphere, RAW

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'results/compact_pilot_20261207/tic382044802'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--document-figure', type=Path, help='Optional external manuscript copy to compare')
    args=parser.parse_args()
    checks = {}
    verified = {}
    for kind in ['sed','radio']:
        manifest=json.loads((BASE/kind/'inputs.json').read_text())
        matches={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest for name,digest in manifest.items()}
        checks[kind+'_input_hashes']=all(matches.values());verified[kind]=len(matches)
    model=Photosphere()
    table=fits.getdata(RAW/'ckp00_6500.fits',1)
    bolometric_ratio=float(np.trapezoid(table['g40'].astype(float),table['WAVELENGTH'].astype(float))/(5.670374419e-5*6500**4))
    checks['surface_flux_normalization']=abs(bolometric_ratio-1)<.01
    # An independent analytic continuum checks interpolation over the 10--20 um gap.
    wave=model.wave.astype(float)
    grid=np.geomspace(1e5,3e5,2001)
    rj=(wave/1e5)**-4
    power_law_error=float(np.max(np.abs(model.interpolate_spectrum(grid,rj)/(grid/1e5)**-4-1)))
    checks['infrared_power_law_recovery']=power_law_error<1e-12
    def planck(w):
        meters=w*1e-10
        return 2*h*c*c/meters**5/np.expm1(h*c/(meters*k*6600))
    # Only the long-wavelength part is needed; avoid numerical overflow in the far UV.
    planck_grid=np.ones_like(wave)
    ir=wave>=99800;planck_grid[ir]=planck(wave[ir])
    continuum_errors={}
    for name, filt in zip(['B','V','G','BP','RP','J','H','Ks','W1','W2','W3','W4'],model.filters):
        if name not in ['W3','W4']:continue
        w,response,_,_=filt
        # Fill the dense part of the input grid with the same analytic continuum.
        valid=wave>3e4;planck_grid[valid]=planck(wave[valid])
        estimated=np.trapezoid(model.interpolate_spectrum(w,planck_grid)*response,w)
        direct=np.trapezoid(planck(w)*response,w)
        continuum_errors[name]=float(estimated/direct-1)
    checks['infrared_continuum_integration']=max(abs(v) for v in continuum_errors.values())<.01
    sed=json.loads((BASE/'sed/summary.json').read_text())
    checks['sed_fit_converged']=sed['optimizer_success']
    checks['wise_excluded_from_fit']=set(sed['held_out_bands']).isdisjoint(sed['fitted_bands'])
    checks['w4_is_detection']=float(sed['allwise_match']['w4snr'])>=2 and sed['allwise_match']['ph_qual'][3]!='U'
    radio=json.loads((BASE/'radio/summary.json').read_text())
    checks['atnf_complete_position_parse']=radio['atnf']['usable_positions']==radio['atnf']['total_entries']==4503
    checks['radio_image_coverage']=all(m['finite_fraction']==1 for m in radio['images'])
    checks['radio_nearby_feature_retained']='weak_nearby_feature' in radio
    for filename in ['racs_low.xml','racs_mid.xml','sumss.xml','pulsars.xml']:
        v=parse(ROOT/'data/raw/candidate_382044802_radio'/filename)
        checks[filename+'_valid']=bool(list(v.iter_tables())) and not any(
            i.name=='QUERY_STATUS' and i.value=='ERROR' for r in v.resources for i in r.infos)
    pixel=json.loads((BASE/'prf_centroids_per_event/validation.json').read_text())
    sky=json.loads((BASE/'prf_centroids_per_event/sky_context.json').read_text())
    checks['historical_pixel_validation_retained']=pixel['passed'] and pixel['events']==35 and pixel['mocks']==2345
    checks['sky_inputs_unchanged']=all(hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest
                                     for name,digest in sky['input_sha256'].items())
    source=BASE/'prf_centroids_per_event/centroid_offsets_with_field.pdf'
    if args.document_figure is not None:
        checks['paper_figure_identical']=source.read_bytes()==args.document_figure.read_bytes()
    result=dict(checked_utc=datetime.now(timezone.utc).isoformat(),passed=all(checks.values()),checks=checks,
        verified_input_count=verified,bolometric_flux_over_sigma_T4=bolometric_ratio,
        infrared_power_law_max_relative_error=power_law_error,infrared_planck_band_relative_error=continuum_errors,
        figure_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        runtime={'python':platform.python_version(),'numpy':np.__version__},
        scope='Input identities, surface-flux units, infrared interpolation/integration, fit selection and query/image coverage. Historical pixel checks are inspected, not rerun; no physical classification is validated.')
    out=ROOT/'mceg/evidence/20261207/tic382044802'
    out.mkdir(parents=True,exist_ok=True)
    (out/'validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
    assert result['passed']


if __name__=='__main__':
    main()

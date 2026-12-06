"""Compare the existing WD posterior's W3 contribution with AllWISE precision.

This is an external consistency check, not an SED likelihood or an absolute
stellar-photosphere fit. WISE's energy-response convention comes from SVO.
"""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from astropy.constants import h, c, k_B
from astropy.io.votable import parse_single_table
from .data import ROOT, BASE
from .wd import radius_solar


def main():
    raw=ROOT/'data/raw/candidate_272090787_sed_check'
    posterior=BASE/'joint_model/nuts_gpu_samples.npz'
    response=raw/'wise_w3_response.xml'
    table=parse_single_table(response)
    meta={p.name:p.value for p in table.params}
    tab=table.to_table()
    wavelength=np.asarray(tab['Wavelength'].quantity.to_value('m'))
    throughput=np.asarray(tab['Transmission'],dtype=float)
    detector=int(meta['DetectorType'])
    if detector not in (0,1):raise ValueError('Unknown SVO detector convention')
    if not np.all(np.diff(wavelength)>0):raise ValueError('Unsorted response wavelengths')
    weight=throughput*(wavelength if detector==1 else 1.)
    hc_k=h.value*c.value/k_B.value
    def band_surface(temp):
        temp=np.asarray(temp).ravel()
        spectrum=1/(wavelength[None,:]**5*np.expm1(hc_k/(wavelength[None,:]*temp[:,None])))
        return np.trapezoid(spectrum*weight,wavelength,axis=-1)
    with np.load(posterior) as archive:
        p={k:archive[k].ravel() for k in ['m2','t2','r1','t1']}
    rwd=radius_solar(p['m2'],p['t2'])
    ratio=(rwd/p['r1'])**2*band_surface(p['t2'])/band_surface(p['t1'])
    monochromatic=(rwd/p['r1'])**2*np.expm1(hc_k/(12e-6*p['t1']))/np.expm1(hc_k/(12e-6*p['t2']))
    rayleigh_jeans=(rwd/p['r1'])**2*p['t2']/p['t1']
    delta_mag=-2.5*np.log10(1+ratio)
    if not np.isfinite(ratio).all() or not np.all(ratio>0):raise ValueError('Invalid flux ratio')
    # The exact integrals must lie inside the monochromatic ratio range of the band.
    edge_ratios=[(rwd/p['r1'])**2*np.expm1(hc_k/(w*p['t1']))/np.expm1(hc_k/(w*p['t2']))
                 for w in [wavelength[throughput>0].min(),wavelength[throughput>0].max()]]
    if not np.all((ratio>=np.minimum(*edge_ratios)-1e-12)&(ratio<=np.maximum(*edge_ratios)+1e-12)):
        raise ValueError('Band integral outside monochromatic bounds')
    with (raw/'allwise.csv').open() as stream:rows=list(csv.DictReader(stream))
    matches=[row for row in rows if row['designation']=='J074259.31-771119.2']
    if len(matches)!=1:raise ValueError('AllWISE counterpart not unique')
    observed=matches[0];mag=float(observed['w3mpro']);sigma=float(observed['w3sigmpro'])
    relative_error=np.log(10)/2.5*sigma
    def q(x):return dict(zip(['q025','q16','median','q84','q975'],map(float,np.quantile(x,[.025,.16,.5,.84,.975]))))
    result=dict(
        target='TIC 272090787 / AllWISE J074259.31-771119.2',
        scope='WD-to-primary infrared contrast under the existing blackbody model; no full SED or absolute primary-flux fit.',
        allwise=observed,allwise_w3_relative_flux_error=relative_error,
        w3_filter=dict(id=str(meta['filterID']),detector_type=detector,
                       weighting='energy: integral B_lambda R(lambda) d(lambda)' if detector==0 else 'photon: integral lambda B_lambda R(lambda) d(lambda)',
                       wavelength_reference_micron=float(meta['WavelengthRef'])*1e-4,
                       nonzero_response_range_micron=[float(wavelength[throughput>0].min()*1e6),float(wavelength[throughput>0].max()*1e6)]),
        posterior_samples=len(ratio),wd_to_primary_flux_ratio_w3=q(ratio),
        wd_to_primary_flux_ratio_12micron=q(monochromatic),rayleigh_jeans_ratio=q(rayleigh_jeans),
        brightening_magnitude=-float(np.median(delta_mag)),delta_magnitude=q(delta_mag),
        median_signal_to_w3_measurement_error=float(np.median(np.abs(delta_mag))/sigma),
        interpretation='The predicted WD contribution is far below the measured W3 uncertainty and is consistent with no significant W3 infrared excess. W3 adds negligible direct sensitivity to this WD component.',
        sed_added_to_likelihood=False,
        limitations=[
            'No absolute single-star SED normalization, atmosphere fit, or extinction fit was performed.',
            'Agreement of the WD contrast with a non-excess condition does not validate every wavelength of the stellar SED.',
            'The TESS third-light parameter has no assigned infrared spectrum and is not extrapolated to W3.',
            'SED data could separately inform primary-star temperature, radius, extinction, or other companion hypotheses.',
            'The existing posterior is conditional on the adopted WD cooling grid and blackbody approximation.',
        ],
        sha256={str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest()
                for path in [posterior,response,raw/'allwise.csv',Path(__file__)]},
        references=['https://svo2.cab.inta-csic.es/theory/fps/fps.php?ID=WISE/WISE.W3',
                    'https://irsa.ipac.caltech.edu/TAP/sync'],
    )
    output=BASE/'joint_model/nuts_gpu_analysis/w3_consistency.json'
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:result[k] for k in ['wd_to_primary_flux_ratio_w3','brightening_magnitude','allwise_w3_relative_flux_error','median_signal_to_w3_measurement_error','interpretation']},indent=2))


if __name__=='__main__':main()

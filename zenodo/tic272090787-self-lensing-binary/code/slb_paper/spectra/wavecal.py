"""Re-calibrated wavelengths for the object-fibre spectra (own code).
lambda_topo(epoch e, order o, pixel x) = lambda_DRS,epoch3,fibre1,o( x - s_e(x, o) ) / (1 + bc3/c)
where lambda_DRS,epoch3 is the dispersion relation of the 2024-03-30 spectrum recovered in s11_dispersion.py (the only night
with a healthy ThAr solution: 908 lines, rms 0.0052 A), s_e the pixel drift of epoch e relative to epoch 3 measured from the
simultaneous ThAr+Ne lamp fibre (s12_lamp_drift.py; s_3 = 0), and bc3 the barycentric shift the DRS folded into its rebinning.
Fluxes: flat-fielded optimally extracted orders (DRS stage 5, fibre 1); noise from the extracted counts (stage 4)."""
import os, json, numpy as np
from numpy.polynomial import chebyshev as Ch
from common import HERE, C_KMS
import drs
NPX = 4096; X = np.arange(NPX, dtype=float); XN = 2*X/(NPX - 1) - 1
_D = np.load(os.path.join(HERE, "data", "dispersion_recovered.npz"))
_L = np.load(os.path.join(HERE, "data", "lamp_drift.npz"))
_EP = json.load(open(os.path.join(HERE, "data", "epochs.json")))
GAIN = 2.962       # header ESO PRO REC1 CCD_GAIN; only used for relative weights
def drift_px(epn, o, x=X):
    if epn == 3: return np.zeros_like(x)
    cf = _L[f"cheb2d_e{epn}"]
    xn = 2*x/(NPX - 1) - 1; on = 2*(np.clip(o, 6, 31) - 6)/25 - 1
    V = np.stack([Ch.chebval(xn, np.eye(4)[i])*Ch.chebval(on, np.eye(3)[k]) for i in range(4) for k in range(3)], axis=-1)
    return V @ cf
def wave_drs(epn, o, x=X):
    """Wavelengths as assigned by the pipeline for this epoch (includes the pipeline barycentric shift)."""
    return Ch.chebval(2*x/(NPX - 1) - 1, _D[f"coef_e{epn}_f1"][o])
def wave_topo(epn, o, x=X):
    """Re-calibrated wavelengths in the observatory frame (air, Angstrom)."""
    c3 = _D["coef_e3_f1"][o]
    xx = x - drift_px(epn, o, x)
    return Ch.chebval(2*xx/(NPX - 1) - 1, c3)/(1 + _EP[2]["barycorr_header_kms"]/C_KMS)
_cache = {}
def order(epn, o, variant="1"):
    """Return (lambda_topo, flux, sigma) for native pixels of order index o (0..38)."""
    key = (epn, variant)
    if key not in _cache:
        ff, _ = drs.image(epn, variant + "051"); raw, _ = drs.image(epn, variant + "041")
        _cache[key] = (ff, raw)
    ff, raw = _cache[key]
    f = ff[o].copy(); r = raw[o]
    with np.errstate(divide="ignore", invalid="ignore"):
        # photon + read noise of the extracted counts (ADU); ~9 pixel-wide extraction aperture, RON 1.69 ADU-equivalent
        var_raw = np.clip(r, 0, None)/GAIN + 9*1.7**2
        sig = np.where(r > 0, f*np.sqrt(var_raw)/np.maximum(r, 1e-9), np.inf)
    sig[~np.isfinite(sig) | (f <= 0)] = np.inf
    return wave_topo(epn, o), f, sig
def bary_factor(epn):
    return 1 + _EP[epn - 1]["barycorr_astropy_kms"]/C_KMS

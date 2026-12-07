"""PHOENIX template handling: cut-outs (cache/phoenix/phx_T_g_z.npy, vacuum, erg/s/cm^2/cm) -> air wavelengths ->
uniform log-lambda grid -> instrumental + macroturbulent + rotational broadening.  Own code."""
import os, numpy as np
from scipy.signal import fftconvolve
from common import HERE, C_KMS, vac_to_air, gauss_kernel_kms, rot_kernel_kms, macro_kernel_kms
CD = os.path.join(HERE, "cache", "phoenix")
DV_FINE = 0.4          # km/s, log-lambda step used when broadening native PHOENIX spectra
_wave_air = None
def wave_air():
    global _wave_air
    if _wave_air is None:
        _wave_air = vac_to_air(np.load(os.path.join(CD, "wave_vac_cut.npy")))
    return _wave_air
def loggrid(lo=3860.0, hi=6940.0, dv=DV_FINE):
    return np.arange(np.log(lo), np.log(hi), dv/C_KMS)
def phx_native(teff, logg, mh):
    return np.load(os.path.join(CD, f"phx_{int(teff)}_{logg:.1f}_{mh:+.1f}.npy")).astype(float)
def conv(y, k):
    if len(k) == 1: return y
    pad = len(k)//2
    yy = np.concatenate([np.full(pad, y[0]), y, np.full(pad, y[-1])])
    return fftconvolve(yy, k, mode="same")[pad:-pad]
def phx_broadened(teff, logg, mh, R=48000.0, vmac=0.0, vsini=0.0, eps=0.6, lo=3860.0, hi=6940.0, dv=DV_FINE):
    """Return (ln lambda_air grid, flux) broadened by a Gaussian LSF of resolving power R, radial-tangential macroturbulence
    vmac and rotation vsini (all km/s)."""
    lg = loggrid(lo, hi, dv)
    y = np.interp(lg, np.log(wave_air()), phx_native(teff, logg, mh))
    if R:
        y = conv(y, gauss_kernel_kms(C_KMS/R/2.354820045, dv))
    if vmac > 0: y = conv(y, macro_kernel_kms(vmac, dv))
    if vsini > 0: y = conv(y, rot_kernel_kms(vsini, dv, eps))
    return lg, y

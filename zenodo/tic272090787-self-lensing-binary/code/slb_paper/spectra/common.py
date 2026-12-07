"""Shared helpers for the FEROS analysis of TIC 272090787 (Gaia DR3 5213080743808714112).
All scripts in this folder are run as:  .venv/bin/python -I <script>.py   (-I because downloaded files are read)."""
import os, glob, json
import numpy as np
from astropy.io import fits

HERE = os.path.dirname(os.path.abspath(__file__))
FEROS_DIR = "/PROJECT_ROOT/discovery/harden/priorart_A_catalogues/cache/feros"
FILES = sorted(glob.glob(FEROS_DIR + "/ADP*.fits"))
C_KMS = 299792.458
# target (Gaia DR3 5213080743808714112, epoch 2016.0, ICRS)
RA_DEG, DEC_DEG = 115.74718853, -77.18864788
PMRA, PMDEC = 1.609, 31.642         # mas/yr (gaia_source; adequate for barycentric corrections)
PLX_NSS = 8.1149                    # mas
# TESS pulse ephemeris (BJD_TDB)
T0_TESS, ET0_TESS = 2457000.0 + 1488.7630, 0.0057
P_TESS, EP_TESS = 79.60280, 0.00037

def load(fn):
    with fits.open(fn) as h:
        p = h[0].header; d = h[1].data
        w = np.array(d["WAVE"][0], float); f = np.array(d["FLUX"][0], float)
    return w, f, p

def air_to_vac(w_air):
    """Ciddor (1996) as used by VALD / Morton (2000), wavelengths in Angstrom."""
    s2 = (1e4/np.asarray(w_air, float))**2
    n = 1 + 0.00008336624212083 + 0.02408926869968/(130.1065924522 - s2) + 0.0001599740894897/(38.92568793293 - s2)
    return w_air*n

def vac_to_air(w_vac):
    """IAU standard (Morton 2000, ApJS 130, 403) vacuum -> air, wavelengths in Angstrom."""
    s2 = (1e4/np.asarray(w_vac, float))**2
    n = 1 + 0.0000834254 + 0.02406147/(130 - s2) + 0.00015998/(38.9 - s2)
    return w_vac/n

def gauss_kernel_kms(sig_kms, dv):
    hw = int(np.ceil(5*sig_kms/dv)); x = np.arange(-hw, hw+1)*dv
    k = np.exp(-0.5*(x/sig_kms)**2); return k/k.sum()

def rot_kernel_kms(vsini, dv, eps=0.6):
    """Gray (2005) rotational broadening kernel with linear limb darkening eps, on a uniform velocity grid of step dv."""
    if vsini <= 0.05: return np.array([1.0])
    hw = int(np.ceil(vsini/dv)) + 1; x = np.arange(-hw, hw+1)*dv/vsini
    # integrate the kernel over each pixel for accuracy at small vsini
    sub = 21; off = (np.arange(sub) - (sub-1)/2)/sub*dv/vsini
    k = np.zeros(len(x))
    for o in off:
        xx = x + o; m = np.abs(xx) < 1
        y = 1 - xx[m]**2
        k[m] += (2*(1-eps)*np.sqrt(y) + 0.5*np.pi*eps*y)/(np.pi*(1-eps/3))
    return k/k.sum()

def macro_kernel_kms(zeta, dv):
    """Radial-tangential macroturbulence (Gray 2005; equal radial and tangential areas), disc-integrated kernel
    computed numerically on a uniform velocity grid of step dv. zeta in km/s."""
    if zeta <= 0.05: return np.array([1.0])
    hw = int(np.ceil(4*zeta/dv)) + 1; v = np.arange(-hw, hw+1)*dv
    mu = (np.arange(200) + 0.5)/200.0            # cos(theta) over the disc, weight mu dmu (no limb darkening in the kernel)
    k = np.zeros(len(v))
    for m in mu:
        sr = max(zeta*m, 1e-3*zeta); st = max(zeta*np.sqrt(1-m*m), 1e-3*zeta)
        # radial component: Gaussian with dispersion zeta*cos(theta); tangential: zeta*sin(theta); 'zeta' is the most probable
        # velocity so the Gaussian is exp(-(v/(zeta mu))^2)
        k += m*(0.5*np.exp(-(v/sr)**2)/(np.sqrt(np.pi)*sr) + 0.5*np.exp(-(v/st)**2)/(np.sqrt(np.pi)*st))
    k *= dv
    return k/k.sum()

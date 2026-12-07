"""Size of Doppler beaming and ellipsoidal variation for TIC 272090787, the two effects that the light-curve
model of the paper neglects (sentence at the end of the first paragraph of the light-curve section).

Formulas as in Dixon et al. 2026 (arXiv:2609.21708), Sections 2.4 and 2.5:
  beaming      dF/F = (5 - beta) v_los / c,  5 - beta = x e^x / (e^x - 1),  x = h c / (lambda k T_eff)   (blackbody)
  ellipsoidal  A_EV = alpha sin^2 i (M_WD / M_1) (R_1 / a)^3,  alpha = 1
Inputs are the adopted values of the paper (FEROS + TESS solution).  The beaming factor is given at the TESS band
centre and as a photon-weighted mean over a 600-1000 nm top-hat band; a real stellar spectrum would change it by a
few per cent, which does not matter for "about 250 ppm".
Run: python -I c05_beaming_ellipsoidal.py
"""
import json
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
C_KMS = 299792.458
HC_K = 14387.77          # h c / k in micron K

K1 = 22.13               # km/s, velocity semi-amplitude of the G star
P = 79.60302             # days
TEFF = 5575.0            # K
M1, MWD = 0.997, 0.615   # Msun (adopted primary mass, dynamical WD mass)
A_OVER_R1 = 101.1        # a / R1 from Kepler's third law
T_PULSE_HR = 4.80        # duration of the pulse
PULSE_PPM = 1064.0       # pulse height
ORDERS_PULSE = [1, 2, 4, 2, 1, 3, 3, 2, 2, 3, 2]   # adopted baseline orders, lightcurve_v2/results_v2.json
ORDERS_OCC = [2, 2, 3, 3, 3, 1]


def beam_factor(lam_um, teff):
    x = HC_K / (lam_um * teff)
    return x * np.exp(x) / (np.exp(x) - 1.0)


def planck_lambda(lam_um, teff):
    x = HC_K / (lam_um * teff)
    return lam_um ** -5 / (np.exp(x) - 1.0)


lam = np.linspace(0.60, 1.00, 4001)
w = lam * planck_lambda(lam, TEFF)                 # photon-counting weight
b_centre = float(beam_factor(0.7865, TEFF))
b_band = float(np.sum(w * beam_factor(lam, TEFF)) / np.sum(w))

out = {"inputs": dict(K1_kms=K1, P_days=P, Teff_K=TEFF, M1=M1, MWD=MWD, a_over_R1=A_OVER_R1,
                      pulse_hours=T_PULSE_HR, pulse_ppm=PULSE_PPM)}
for name, b in (("band_centre_786nm", b_centre), ("tophat_600_1000nm", b_band)):
    amp = b * K1 / C_KMS * 1e6                     # ppm, semi-amplitude over the orbit
    slope = 2 * np.pi * amp / P                    # ppm per day at conjunction (circular orbit)
    across = slope * T_PULSE_HR / 24.0
    out["beaming_" + name] = dict(factor=b, semi_amplitude_ppm=amp, slope_ppm_per_day=slope,
                                  change_across_pulse_ppm=across, fraction_of_pulse_height=across / PULSE_PPM)
    print("beaming (%s): factor %.2f, semi-amplitude %.0f ppm, slope at conjunction %.1f ppm/day, "
          "%.1f ppm across the pulse (%.2f%% of its height)" % (name, b, amp, slope, across, 100 * across / PULSE_PPM))

ell = (MWD / M1) * A_OVER_R1 ** -3 * 1e6
out["ellipsoidal_ppm"] = {"alpha_1.0": ell, "alpha_1.3": 1.3 * ell}
print("ellipsoidal amplitude: %.2f ppm (alpha = 1), %.2f ppm (alpha = 1.3)" % (ell, 1.3 * ell))

out["baseline_orders"] = dict(pulses=ORDERS_PULSE, occultations=ORDERS_OCC,
                              all_include_linear_term=bool(min(ORDERS_PULSE + ORDERS_OCC) >= 1))
print("lowest adopted baseline order: %d (a linear trend is absorbed at every epoch)" % min(ORDERS_PULSE + ORDERS_OCC))
json.dump(out, open(os.path.join(HERE, "c05_beaming_ellipsoidal.json"), "w"), indent=1)

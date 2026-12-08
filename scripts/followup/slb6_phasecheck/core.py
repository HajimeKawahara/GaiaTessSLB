"""Independent SLB6 phase-curve predictions and linear observation operators.

Inputs are pinned by hash. No fitted light-curve code is modified or imported.
"""
import json
import numpy as np
from astropy import constants
from astropy.io import fits
from astropy.io.votable import parse_single_table
from scipy.interpolate import RegularGridInterpolator

from .inputs import InputBundle
C = 299792.458
RSUN_AU = (constants.R_sun / constants.au).value
GM = constants.G.value * constants.M_sun.value * 86400**2 / constants.au.value**3
AU_KMS = constants.au.value / 86400 / 1000
C_AUDAY = C / AU_KMS


def quantiles(x):
    return dict(zip(["p16", "median", "p84"], np.quantile(x, [.16, .5, .84]).tolist()))


def geometry(p):
    a = (GM * (p["m1"] + p["m2"]) * (p["period"] / (2*np.pi))**2)**(1/3)
    e = np.hypot(p["h"], p["k"])
    a1 = a * p["m2"] / (p["m1"] + p["m2"])
    kval = 2*np.pi*a1*np.sqrt(1-p["cosi"]**2)/p["period"]/np.sqrt(1-e**2)*AU_KMS
    return a, a1, e, kval


def orbital_state(time, p, tref):
    """Unit relative primary z direction and true anomaly; +z is receding."""
    e = np.hypot(p["h"], p["k"])
    omega = np.arctan2(p["k"], p["h"])
    mean = (p["lambda0"] + 2*np.pi*(time-tref)/p["period"] - omega + np.pi) % (2*np.pi) - np.pi
    eccentric = mean.copy()
    for _ in range(10):
        step = (eccentric-e*np.sin(eccentric)-mean)/(1-e*np.cos(eccentric))
        eccentric -= step
        if np.max(abs(step), initial=0.) < 2e-14:
            break
    x, y = np.cos(eccentric)-e, np.sqrt(1-e**2)*np.sin(eccentric)
    z = (np.sin(omega)*x+np.cos(omega)*y)*np.sqrt(1-p["cosi"]**2)
    nu = np.arctan2(y, x)
    return z, nu


def rv_shape(time, p, tref, component=1):
    """RV/K at retarded emission time. The secondary K carries its own sign."""
    a, a1, _, _ = geometry(p)
    scale = a1 if component == 1 else a1-a
    emitted = np.asarray(time) + np.zeros_like(p["period"])
    for _ in range(3):
        emitted = time-scale*orbital_state(emitted, p, tref)[0]/C_AUDAY
    nu = orbital_state(emitted, p, tref)[1]
    return np.cos(nu+np.arctan2(p["k"], p["h"]))+p["h"]


def extinction(wave):
    x = np.minimum(1e4 / wave, 3.3)
    y = x-1.82
    a = np.polyval([.32999, -.77530, .01979, .72085, -.02427, -.50447, .17699, 1], y)
    b = np.polyval([-2.09002, 5.30260, -.62251, -5.38434, 1.07233, 2.28305, 1.41338, 0], y)
    return np.where(x < 1.1, (.574-.527/3.1)*x**1.61, a+b/3.1)


class Spectra:
    """Photon-weighted CK04 Doppler derivative; linear interpolation of fluxes."""
    def __init__(self, inputs=None, metal=-.0445, logg=4.1398, av=.03970846):
        inputs = inputs or InputBundle()
        table = parse_single_table(inputs.path("tess_response.xml")).to_table()
        fw, ft = np.array(table["Wavelength"]), np.array(table["Transmission"])
        self.wave = np.linspace(fw[0], fw[-1], 11201)
        self.transmission = np.interp(self.wave, fw, ft)
        self.temps = np.arange(6000., 7251., 250.)
        spectra = []
        for abundance in ["ckm05", "ckp00"]:
            group = []
            for temp in self.temps:
                tab = fits.getdata(inputs.path(f"atmosphere/{abundance}_{int(temp)}.fits"), 1)
                self.atmos_wave = np.asarray(tab["WAVELENGTH"], float)
                group.append([np.asarray(tab[f"g{int(g*10):02d}"], float) for g in [3.5, 4., 4.5]])
            spectra.append(group)
        grid = RegularGridInterpolator(([-.5, 0.], self.temps, [3.5, 4., 4.5]), np.array(spectra))
        beta = 43.94608 / C
        doppler = np.sqrt((1+beta)/(1-beta))
        weight = self.transmission*self.wave*10**(-.4*av*extinction(self.wave))
        numerator, denominator = [], []
        for temp in self.temps:
            spec = grid([[metal, temp, logg]])[0]
            def integrate(d):
                return np.trapezoid(weight*d**5*np.interp(d*self.wave, self.atmos_wave, spec), self.wave)
            denominator.append(integrate(1.))
            numerator.append((integrate(doppler)-integrate(1/doppler))/(2*beta))
        self.numerator, self.denominator = np.array(numerator), np.array(denominator)

    def coefficient(self, temp):
        temp = np.asarray(temp)
        if np.any((temp < self.temps[0]) | (temp > self.temps[-1])):
            raise ValueError("Temperature outside cached CK04 grid; no extrapolation.")
        return np.interp(temp, self.temps, self.numerator)/np.interp(temp, self.temps, self.denominator)

    def blackbody(self, temp):
        temp = np.atleast_1d(temp)
        x = 1.438776877e8 / (temp[:, None]*self.wave)
        weight = self.transmission*self.wave**-4 / np.expm1(x)
        return np.trapezoid(weight*x/(-np.expm1(-x)), self.wave, axis=1)/np.trapezoid(weight, self.wave, axis=1)


class Prediction:
    """Frozen WD posterior; SAP fluxes never enter this constructor."""
    def __init__(self, draws=256, seed=382044802, alpha=1.3, inputs=None):
        self.inputs = inputs or InputBundle()
        keys = ["period", "lambda0", "h", "k", "cosi", "m1", "m2", "r1", "t1", "t2", "third_light"]
        with np.load(self.inputs.path("posterior.npz")) as src:
            samples = {k: src[k].ravel() for k in keys}
        with np.load(self.inputs.path("derived.npz")) as src:
            derived = {k: src[k] for k in ["f_tess", "a_au", "K_kms", "e", "primary_epoch_cycle_zero_btjd"]}
        np.testing.assert_allclose(derived["e"], np.hypot(samples["h"], samples["k"]), rtol=1e-12)
        np.testing.assert_allclose(geometry(samples)[3], derived["K_kms"], rtol=1e-10)
        supported = (samples["t1"] >= 6000) & (samples["t1"] <= 7250)
        self.indices = np.random.default_rng(seed).choice(np.flatnonzero(supported), size=draws, replace=False)
        self.p = {k: v[self.indices, None] for k, v in samples.items()}
        self.full_median = {k: float(np.median(v)) for k, v in samples.items()}
        self.t0 = float(np.median(derived["primary_epoch_cycle_zero_btjd"]))
        self.period = float(np.median(samples["period"]))
        self.tref = json.loads(self.inputs.path("fit_definition.json").read_text())["model_reference_btjd"]
        self.t0_draws = derived["primary_epoch_cycle_zero_btjd"][self.indices, None]
        self.flux_ratio = derived["f_tess"][self.indices, None]
        self.alpha = alpha
        self.spectra = Spectra(self.inputs)
        self.b1 = self.spectra.coefficient(self.p["t1"][:, 0])[:, None]
        self.b1_bb = self.spectra.blackbody(self.p["t1"][:, 0])[:, None]
        self.b2 = self.spectra.blackbody(self.p["t2"][:, 0])[:, None]
        a, _, _, kval = geometry(self.p)
        self.kval = kval
        self.amplitude_beam = (self.b1*kval-self.flux_ratio*self.b2*kval*self.p["m1"]/self.p["m2"])/(1+self.flux_ratio)/C*1e6
        self.amplitude_ellip = alpha*self.p["m2"]/self.p["m1"]*(self.p["r1"]*RSUN_AU/a)**3*(1-self.p["cosi"]**2)/(1+self.flux_ratio)*1e6
        self.reference_amplitudes = np.array([self.amplitude_beam.mean(), self.amplitude_ellip.mean()])
        self.summary = dict(draws=draws, available_draws=len(supported), ck04_supported_draws=int(supported.sum()),
                            beam_intrinsic_ppm=quantiles(self.amplitude_beam[:, 0]),
                            ellip_intrinsic_ppm=quantiles(self.amplitude_ellip[:, 0]),
                            alpha_ellip=alpha, alpha_sensitivity=[1.2, 1.6],
                            atmosphere=dict(metallicity=-.0445, logg=4.1398, Av=.03970846),
                            theory_band="Conditional 16--84% frozen posterior, fixed atmosphere and alpha; sensitivity cases are separate.",
                            dilution="SAP: sector CROWDSAP once; PDCSAP control: no additional CROWDSAP correction. Fiducial residual third_light is a separate sensitivity case.")

    def curves(self, time, exposure=0.):
        t = np.atleast_1d(time)[None, :]
        p, ft = self.p, self.flux_ratio
        v1 = self.kval*rv_shape(t, p, self.tref, 1)
        v2 = -self.kval*p["m1"]/p["m2"]*rv_shape(t, p, self.tref, 2)
        # Midpoint exposure approximation; validated against quadrature in tests.
        beam = -(self.b1*v1+ft*self.b2*v2)/(1+ft)/C*1e6
        phi = 2*np.pi*(t-self.t0_draws)/p["period"]
        ellip = -self.amplitude_ellip*np.cos(2*phi)*np.sinc(2*np.asarray(exposure)/p["period"])
        bb = -(self.b1_bb*v1+ft*self.b2*v2)/(1+ft)/C*1e6
        residual_dilution = (beam+ellip)/(1+p["third_light"])
        return dict(beam=beam.T, ellip=ellip.T, blackbody=(bb+ellip).T,
                    residual_dilution=residual_dilution.T)


def exclusion_mask(time, cadence, sector, fiducial, t0, period):
    used = np.zeros(len(time), bool)
    for event in fiducial["events"]:
        if event["sector"] == sector:
            used |= abs(time-event["center"]) <= fiducial["half_window_days"]+cadence/2
    phase_days = (time-t0+.5*period) % period-.5*period
    # Uniform primary +/-1 d mask also excludes conjunctions that were absent
    # from the fiducial event list; this avoids uneven inclusion of local baselines.
    other_event = (abs(phase_days) <= 1.+cadence/2) | (abs(abs(phase_days)-.5*period) <= .4+cadence/2)
    return used | other_event, used


def bin_values(time, values, errors, cadence, minutes=10.):
    """Uniform-bin arithmetic means, original-error propagation, no gap mixing."""
    if cadence >= .99*minutes/1440:
        return time, values, errors, np.full(len(time), cadence), np.ones(len(time), int)
    _, first, ix, count = np.unique(np.floor((time-time[0])/(minutes/1440)).astype(int),
                                    return_index=True, return_inverse=True, return_counts=True)
    last = first+count-1
    dt = np.diff(time)
    jumps = np.r_[0, np.cumsum(dt > 1.6*cadence)]
    keep = (count >= max(1, int(.6*minutes/1440/cadence))) & ((jumps[last]-jumps[first]) == 0)
    n = count[keep]
    output = {k: (np.bincount(ix, weights=v)/count)[keep] for k, v in values.items()}
    error = {k: (np.sqrt(np.bincount(ix, weights=v*v))/count)[keep] for k, v in errors.items()}
    t = (np.bincount(ix, weights=time)/count)[keep]
    return t, output, error, time[last[keep]]-time[first[keep]]+cadence, n


def load_blocks(manifest, prediction, inject=None):
    fiducial = json.loads(prediction.inputs.path("fiducial_manifest.json").read_text())
    blocks, audit = [], []
    for record in manifest["sectors"]:
        sector = record["sector"]
        with fits.open(prediction.inputs.path(record["path"])) as hdus:
            tab, header = hdus[1].data, hdus[1].header
            cadence = float(header["TIMEDEL"])
            good = (tab["QUALITY"] == 0) & np.isfinite(tab["TIME"])
            for column in ["SAP_FLUX", "PDCSAP_FLUX"]:
                good &= np.isfinite(tab[column]) & (tab[column] > 0) & np.isfinite(tab[column+"_ERR"]) & (tab[column+"_ERR"] > 0)
            for column in ["SAP_BKG", "MOM_CENTR1", "MOM_CENTR2"]:
                good &= np.isfinite(tab[column])
            time = np.asarray(tab["TIME"][good], float)
            values, errors, normalization = {}, {}, {}
            for name, column in [("sap", "SAP_FLUX"), ("pdc", "PDCSAP_FLUX")]:
                norm = float(np.median(tab[column][good]))
                normalization[name] = norm
                values[name] = (np.asarray(tab[column][good], float)/norm-1)*1e6
                errors[name] = np.asarray(tab[column+"_ERR"][good], float)/norm*1e6
            for name, column in [("background", "SAP_BKG"), ("cx", "MOM_CENTR1"), ("cy", "MOM_CENTR2")]:
                values[name] = np.asarray(tab[column][good], float)
            if inject is not None:
                # Equivalent to adding norm*delta_ppm*1e-6 counts to SAP before binning.
                # Original normalization, quality flags, and instrumental columns are held fixed.
                values["sap"] += inject(time, float(header["CROWDSAP"]))
            excluded, old_window = exclusion_mask(time, cadence, sector, fiducial, prediction.t0, prediction.period)
            keep = ~excluded
            assert not np.any(old_window[keep])
            t, value, error, exposure, count = bin_values(time[keep], {k:v[keep] for k,v in values.items()},
                                                         {k:v[keep] for k,v in errors.items()}, cadence)
            assert not exclusion_mask(t, 0., sector, fiducial, prediction.t0, prediction.period)[0].any()
            blocks.append(dict(sector=sector, time=t, values=value, errors=error, exposure=exposure,
                               native_count=count, crowdsap=float(header["CROWDSAP"])))
            audit.append(dict(sector=sector, common_quality_native=int(good.sum()),
                              fiducial_window_native_excluded=int(old_window.sum()),
                              all_event_mask_native_excluded=int(excluded.sum()),
                              held_out_native=int(keep.sum()), binned_points=len(t),
                              retained_native=int(count.sum()), exposure_days=float(exposure.sum()),
                              fiducial_window_overlap=0, crowdsap=float(header["CROWDSAP"]),
                              pdc_method=header.get("PDCMETHD"), normalization=normalization))
    return blocks, audit


class Projection:
    """Apply the same weighted nuisance projection to data and predictions."""
    def __init__(self, block, column="sap", order=1, auxiliary=False):
        self.error = block["errors"][column]
        t = block["time"]
        z = (t-t.mean())/np.ptp(t)
        columns = [z**j for j in range(order+1)]
        if auxiliary:
            for key in ["background", "cx", "cy"]:
                x = block["values"][key]
                if np.std(x) > 0:
                    columns.append((x-x.mean())/x.std())
        design = np.column_stack(columns)/self.error[:, None]
        u, s, _ = np.linalg.svd(design, full_matrices=False)
        rank = int(np.sum(s > s[0]*1e-12))
        self.q = u[:, :rank]
        self.rank = rank

    def whiten(self, value):
        vector = np.asarray(value).ndim == 1
        x = np.asarray(value)[:, None] if vector else np.asarray(value)
        x = x/self.error[:, None]
        result = x-self.q@(self.q.T@x)
        return result[:, 0] if vector else result

    def flux(self, value):
        white = self.whiten(value)
        return white*self.error if white.ndim == 1 else white*self.error[:, None]


def combine_statistics(records, bootstrap=3000, seed=382044802):
    normal = np.array([r["normal"] for r in records])
    rhs = np.array([r["rhs"] for r in records])
    inv = np.linalg.inv(normal.sum(axis=0))
    coefficients = inv@rhs.sum(axis=0)
    scores = rhs-np.einsum("nij,j->ni", normal, coefficients)
    covariance = inv@scores.T@scores@inv*len(records)/(len(records)-1)
    result = dict(sectors=len(records), coefficients_ppm=coefficients.tolist(),
                  white_errors_ppm=np.sqrt(np.diag(inv)).tolist(),
                  sector_cluster_errors_ppm=np.sqrt(np.diag(covariance)).tolist(),
                  sector_cluster_covariance_ppm2=covariance.tolist())
    if bootstrap:
        counts = np.random.default_rng(seed).multinomial(len(records), np.full(len(records), 1/len(records)), bootstrap)
        draws = np.linalg.solve(np.einsum("bn,nij->bij", counts, normal), (counts@rhs)[..., None])[..., 0]
        result["sector_bootstrap_std_ppm"] = draws.std(axis=0, ddof=1).tolist()
        result["sector_bootstrap_quantiles_ppm"] = [quantiles(draws[:, j]) for j in range(4)]
    return result

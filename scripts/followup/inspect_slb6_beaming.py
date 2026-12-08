"""SLB6 beaming prediction and exploratory full-orbit photometric sensitivity.

Run with .venv-nuts/bin/python; no downloads or changes to frozen MCEG products.
The phase-curve regressions are diagnostics, not calibrated detection limits.
"""
from pathlib import Path
import csv
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from astropy.io.votable import parse_single_table

from scripts.followup.inspect_382044802_sed import Photosphere, extinction
from joint_slb.model import EPOCH, radial_velocity

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "results/compact_pilot_20261207/tic382044802"
FIT = BASE / "joint_primary_epochs"
ANALYSIS = FIT / "nuts_gpu_primary_epochs_final_analysis"
OUT = BASE / "beaming_20261208"
C_KMS = 299792.458


def quantiles(x):
    x = np.asarray(x)
    return dict(zip(["p16", "median", "p84"], np.quantile(x[np.isfinite(x)], [.16, .5, .84]).tolist()))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def bin_native(t, y, err, cadence):
    if cadence >= .99 / 144:
        return t, y, err, np.full(len(t), cadence)
    _, first, index, n = np.unique(np.floor((t-t[0])*144).astype(int),
                                  return_index=True, return_inverse=True, return_counts=True)
    span = t[first+n-1]-t[first]
    keep = (n >= max(1, int(.6/144/cadence))) & (span <= np.maximum(n-1, 1)*cadence*1.2)
    return ((np.bincount(index, weights=t)/n)[keep],
            (np.bincount(index, weights=y)/n)[keep],
            (np.sqrt(np.bincount(index, weights=err**2))/n)[keep], (span+cadence)[keep])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pfile = FIT / "nuts_gpu_primary_epochs_final_samples.npz"
    dfile = ANALYSIS / "derived_samples.npz"
    with np.load(pfile) as d:
        samples = {k: d[k].ravel() for k in d.files if not k.startswith("diagnostic_") and k != "unconstrained"}
    with np.load(dfile) as d:
        derived = {k: d[k] for k in d.files}
    np.testing.assert_allclose(derived["e"], np.hypot(samples["h"], samples["k"]), rtol=1e-12)
    p = {k: float(np.median(v)) for k, v in samples.items()}
    tref = json.loads((FIT / "fit_definition.json").read_text())["model_reference_btjd"]
    t0 = float(np.median(derived["primary_epoch_cycle_zero_btjd"]))
    period = p["period"]
    response_path = ROOT / "data/raw/wd_model/tess_response.xml"
    response = parse_single_table(response_path).to_table()
    fw, ft = np.array(response["Wavelength"]), np.array(response["Transmission"])
    wave = np.linspace(fw.min(), fw.max(), 56001)
    transmission = np.interp(wave, fw, ft)
    atmosphere = Photosphere()

    def bb_coefficient(temp):
        x = 1.438776877e8 / (wave*temp)
        flux = wave**-5 / np.expm1(x)
        weight = transmission*wave*flux
        return np.trapezoid(weight*x/(-np.expm1(-x)), wave)/np.trapezoid(weight, wave)

    def ck_coefficient(temp, logg=4.1398, metal=-.0445, av=.03970846, speed=43.94608, step=1):
        w = wave[::step]
        weight = transmission[::step]*w*10**(-.4*av*extinction(w))
        spec = atmosphere.interpolator([[metal, temp, logg]])[0]
        beta = speed/C_KMS
        doppler = np.sqrt((1+beta)/(1-beta))
        def integrated(d):
            return np.trapezoid(weight*d**5*np.interp(w*d, atmosphere.wave, spec), w)
        return (integrated(doppler)-integrated(1/doppler))/(2*beta*integrated(1))

    temps = np.arange(6000., 7251., 25.)
    bbtemps = np.arange(4500., 8501., 25.)
    bbgrid = np.array([bb_coefficient(t) for t in bbtemps])
    ckgrid = np.array([ck_coefficient(t) for t in temps])
    # Do not extrapolate the cached atmosphere grid into rare posterior tails.
    supported = (samples["t1"] >= temps[0]) & (samples["t1"] <= temps[-1])
    bb = np.interp(samples["t1"], bbtemps, bbgrid)
    ck = np.full(len(bb), np.nan)
    ck[supported] = np.interp(samples["t1"][supported], temps, ckgrid)
    k1 = derived["K_kms"]
    abb, ack = bb*k1/C_KMS*1e6, ck*k1/C_KMS*1e6
    # Secondary beaming is opposite in phase; use a blackbody for its tiny contribution.
    wdtemps = np.geomspace(3000, 40000, 150)
    wdcoef = np.interp(samples["t2"], wdtemps, [bb_coefficient(t) for t in wdtemps])
    secondary = derived["f_tess"]*wdcoef*k1*samples["m1"]/samples["m2"]/C_KMS*1e6
    diluted = (ack-secondary)/((1+derived["f_tess"])*(1+samples["third_light"]))
    # Leading equilibrium-tide scale, leaving alpha_ellip explicit.
    ellip_per_alpha = samples["m2"]/samples["m1"]*(samples["r1"]*.00465046726/derived["a_au"])**3*(1-samples["cosi"]**2)*1e6
    prediction = dict(period_days=quantiles(samples["period"]), K_kms=quantiles(k1),
                      teff_K=quantiles(samples["t1"]), bb_coefficient=quantiles(bb),
                      ck04_coefficient=quantiles(ck), bb_semia_ppm=quantiles(abb),
                      ck04_semia_ppm=quantiles(ack), diluted_ck04_semia_ppm=quantiles(diluted),
                      secondary_cancellation_ppm=quantiles(secondary),
                      ellipsoidal_semia_ppm_per_alpha=quantiles(ellip_per_alpha),
                      fixed_atmosphere=dict(logg=4.1398, metallicity=-.0445, Av=.03970846),
                      ck04_supported_draws=int(supported.sum()), total_draws=len(supported),
                      uncertainty_scope="Posterior propagation conditional on fixed CK04 atmosphere assumptions; not total atmosphere uncertainty.")
    checks = dict(ck04_speed_coefficients={str(v): ck_coefficient(6630, speed=v) for v in [1, 43.94608, 100]},
                  ck04_grid_coefficients={str(step): ck_coefficient(6630, step=step) for step in [1, 5, 10]},
                  temperature_metallicity_gravity_sensitivity=[
                      dict(teff=t, metal=m, logg=g, coefficient=ck_coefficient(t, metal=m, logg=g))
                      for t in [6430, 6630, 6830] for m in [-.5, -.29, 0.] for g in [4., 4.5]])
    nsk = np.load(BASE / "joint_primary_epochs_ns/analysis/derived_samples.npz")["K_kms"]
    prediction["ns_K_kms"] = quantiles(nsk)
    prediction["ns_semia_ppm_fixed_teff6630"] = quantiles(nsk*ck_coefficient(6630)/C_KMS*1e6)

    def design(t):
        phi = 2*np.pi*(t-t0)/period
        rv = radial_velocity(t-tref+EPOCH, p, light_time=True)
        # Normalize by K evaluated at the representative parameter vector.
        from joint_slb.model import GM, AU_KMS
        a = (GM*(p["m1"]+p["m2"])*(period/(2*np.pi))**2)**(1/3)
        kval = 2*np.pi*a*p["m2"]/(p["m1"]+p["m2"])*np.sqrt(1-p["cosi"]**2)/period/np.sqrt(1-p["h"]**2-p["k"]**2)*AU_KMS
        return np.column_stack([-(rv-p["gamma"])/kval, np.cos(phi), np.sin(2*phi), np.cos(2*phi)])

    inputs, data, metadata = {}, {"PDCSAP_FLUX": [], "SAP_FLUX": []}, []
    for path in sorted((BASE.parent / "sectors").glob("4763604543604790272_*.json")):
        item = json.loads(path.read_text())
        if not item.get("complete") or item["sector"]["provenance"] not in ["SPOC", "TESS-SPOC"]:
            continue
        row = item["sector"]
        raw = ROOT / row["path"]
        assert sha(raw) == row["sha256"]
        inputs[row["path"]] = row["sha256"]
        with fits.open(raw) as hdus:
            tab, header = hdus[1].data, hdus[1].header
            cadence = float(header["TIMEDEL"])
            for column in data:
                good = (tab["QUALITY"] == 0) & np.isfinite(tab["TIME"]) & np.isfinite(tab[column]) & (tab[column] > 0) & np.isfinite(tab[column+"_ERR"]) & (tab[column+"_ERR"] > 0)
                t = np.asarray(tab["TIME"][good], float)
                norm = np.median(tab[column][good])
                y, err = np.asarray(tab[column][good], float)/norm-1, np.asarray(tab[column+"_ERR"][good], float)/norm
                t, y, err, ex = bin_native(t, y, err, cadence)
                phase_days = (t-t0+.5*period) % period-.5*period
                chosen = (abs(phase_days) > .3) & (abs(abs(phase_days)-.5*period) > .4)
                t, y, err, ex = t[chosen], y[chosen]*1e6, err[chosen]*1e6, ex[chosen]
                block = dict(sector=int(row["sector"]), t=t, y=y, err=err, ex=ex, X=design(t))
                data[column].append(block)
                if column == "PDCSAP_FLUX":
                    sigma = 1.4826*np.median(abs(np.diff(y)-np.median(np.diff(y))))/np.sqrt(2)
                    metadata.append(dict(sector=int(row["sector"]), points=len(t),
                                         exposure_days=float(ex.sum()), span_days=float(np.ptp(t)),
                                         median_error_ppm=float(np.median(err)), point_to_point_ppm=float(sigma),
                                         pdc_method=header.get("PDCMETHD"), crowdsap=header.get("CROWDSAP")))

    def fit_blocks(blocks, order):
        normal, rhs, cached = [], [], []
        for block in blocks:
            t, y, err, X = (block[k] for k in ["t", "y", "err", "X"])
            z = (t-t.mean())/np.ptp(t)
            baseline = np.column_stack([z**j for j in range(order+1)])
            Bw = baseline/err[:, None]
            both = np.column_stack([y, X])/err[:, None]
            projected = both-Bw@np.linalg.lstsq(Bw, both, rcond=None)[0]
            yw, Xw = projected[:, 0], projected[:, 1:]
            normal.append(Xw.T@Xw)
            rhs.append(Xw.T@yw)
            cached.append((block, baseline, Xw, yw))
        normal, rhs = np.array(normal), np.array(rhs)
        inv = np.linalg.inv(normal.sum(axis=0))
        coeff = inv@rhs.sum(axis=0)
        scores = rhs-np.einsum("nij,j->ni", normal, coeff)
        cluster = inv@scores.T@scores@inv*len(blocks)/(len(blocks)-1)
        rng = np.random.default_rng(382044802)
        counts = rng.multinomial(len(blocks), np.full(len(blocks), 1/len(blocks)), size=3000)
        bnormal, brhs = np.einsum("bn,nij->bij", counts, normal), counts@rhs
        bootstrap = np.linalg.solve(bnormal, brhs[..., None])[..., 0]
        # Injection after PDC verifies the linear estimator, not pipeline transfer.
        injected = inv@(rhs.sum(axis=0)+normal.sum(axis=0)[:, 0]*421.)
        assert np.max(abs((injected-coeff)-[421., 0, 0, 0])) < 1e-6
        result = dict(sectors=len(blocks), points=sum(len(b["t"]) for b in blocks),
                      baseline_polynomial_degree=order, coefficients_ppm=coeff.tolist(),
                      formal_white_errors_ppm=np.sqrt(np.diag(inv)).tolist(),
                      sector_cluster_errors_ppm=np.sqrt(np.diag(cluster)).tolist(),
                      sector_bootstrap_beaming_ppm=quantiles(bootstrap[:, 0]),
                      sector_bootstrap_beaming_std_ppm=float(bootstrap[:, 0].std(ddof=1)),
                      injected_increment_recovered_ppm=float(injected[0]-coeff[0]))
        return result, cached

    regressions, plot_cache = {}, {}
    for column, blocks in data.items():
        for order in [0, 1, 2]:
            result, cache = fit_blocks(blocks, order)
            regressions[f"{column}_degree{order}"] = result
            if order == 1:
                plot_cache[column] = (result, cache)
        for low, high in [(1, 13), (27, 39), (61, 69), (87, 96)]:
            result, _ = fit_blocks([b for b in blocks if low <= b["sector"] <= high], 1)
            regressions[f"{column}_S{low}-{high}_degree1"] = result
        for low, high in [(1, 13), (27, 39), (61, 69), (87, 96)]:
            result, _ = fit_blocks([b for b in blocks if not low <= b["sector"] <= high], 1)
            regressions[f"{column}_without_S{low}-{high}_degree1"] = result
    # Diagnostic fold: restore the common fitted phase curve after baseline fitting.
    fig, axes = plt.subplots(2, 1, figsize=(7, 6.6), sharex=True, sharey=True, constrained_layout=True)
    for ax, column in zip(axes, ["SAP_FLUX", "PDCSAP_FLUX"]):
        result, cache = plot_cache[column]
        coeff = np.array(result["coefficients_ppm"])
        phase, flux, sectors = [], [], []
        for block, baseline, _, _ in cache:
            y, X, err = block["y"], block["X"], block["err"]
            nuisance = np.linalg.lstsq(baseline/err[:, None], (y-X@coeff)/err, rcond=None)[0]
            phase.extend(((block["t"]-t0)/period) % 1)
            flux.extend(y-baseline@nuisance-X[:, 1:]@coeff[1:])
            sectors.extend([block["sector"]]*len(y))
        phase, flux, sectors = np.array(phase), np.array(flux), np.array(sectors)
        folded = []
        for low in np.arange(0., 1., .025):
            selected = (phase >= low) & (phase < low+.025)
            means = [flux[selected & (sectors == s)].mean() for s in np.unique(sectors[selected])]
            if len(means) > 1:
                folded.append([low+.0125, np.mean(means), np.std(means, ddof=1)/np.sqrt(len(means))])
        folded = np.array(folded)
        name = column.replace("_FLUX", "")
        ax.errorbar(*folded.T, fmt="o", ms=3, color="black", label=f"{name}; sector SEM")
        phases = np.linspace(0, 1, 1000)
        template = design(t0+period*phases)[:, 0]
        ax.plot(phases, np.nanmedian(ack)*template, color="C1", lw=2, label="Expected CK04 beaming (421 ppm)")
        ax.plot(phases, coeff[0]*template, color="C0", ls="--", label=f"{name} diagnostic fit ({coeff[0]:.0f} ppm)")
        ax.axhline(0, lw=.5, color="gray")
        ax.set(ylabel="Relative flux [ppm]", xlim=(0, 1))
        ax.legend(fontsize=8)
        np.savetxt(OUT / f"{name.lower()}_diagnostic_fold.csv", folded, delimiter=",", header="phase,flux_ppm,sector_sem_ppm", comments="")
    axes[-1].set_xlabel("Orbital phase (primary pulse = 0)")
    fig.savefig(OUT / "beaming_prediction_photometry.png", dpi=180)
    fig.savefig(OUT / "beaming_prediction_photometry.pdf")
    plt.close(fig)
    with (OUT / "sector_sensitivity.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(metadata[0]))
        writer.writeheader(); writer.writerows(metadata)
    for path in [pfile, dfile, response_path, ROOT / "scripts/search/search_compact.py", Path(__file__),
                 ROOT / "scripts/followup/inspect_382044802_sed.py", ROOT / "joint_slb/model.py",
                 FIT / "fit_definition.json", BASE / "sed/summary.json",
                 BASE / "joint_primary_epochs_ns/analysis/derived_samples.npz"]:
        inputs[str(path.relative_to(ROOT))] = sha(path)
    for path in sorted((ROOT / "data/raw/candidate_382044802_sed").glob("ck*.fits")):
        inputs[str(path.relative_to(ROOT))] = sha(path)
    summary = dict(target="SLB6 / TIC 382044802", prediction=prediction, checks=checks,
                   photometry=dict(sectors=len(metadata), points=sum(r["points"] for r in metadata),
                                   exposure_days=sum(r["exposure_days"] for r in metadata),
                                   point_to_point_ppm=quantiles([r["point_to_point_ppm"] for r in metadata]),
                                   median_reported_error_ppm=quantiles([r["median_error_ppm"] for r in metadata]),
                                   pdc_methods={str(m):sum(r["pdc_method"] == m for r in metadata) for m in {r["pdc_method"] for r in metadata}},
                                   selection="QUALITY=0; 10-min bins; +/-0.3 d primary and +/-0.4 d secondary masks; no clipping; no additional flattening; QLP excluded"),
                   coefficient_order=["negative_RV_template", "cos_phase", "sin_2phase", "cos_2phase"],
                   regressions=regressions, inputs_sha256=inputs,
                   limitations=["No calibrated astrophysical detection or upper limit: the PDC transfer function is unknown.",
                                "SAP diagnostics have only low-order per-sector trends, no CBV or pixel/background correction.",
                                "Sector bootstrap assumes sectors are independent; shared systematics are not calibrated.",
                                "Temperature uncertainty uses the frozen WD fit; atmosphere metallicity/gravity are sensitivity cases, not new posterior constraints.",
                                "The NS-case temperature was integrated out; its prediction here uses the same externally assumed primary spectrum.",
                                "No MCEG assessment or frozen fit was changed."])
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(json.dumps({k:summary[k] for k in ["prediction", "photometry", "regressions"]}, indent=2))


if __name__ == "__main__":
    main()

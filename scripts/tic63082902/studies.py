"""MCEG studies downstream of the joint orbit. Run from the repository root."""

from .record import begin, LOG, read, ROOT, WORK

C = "scripts/tic63082902/"
D = str(WORK.relative_to(ROOT)) + "/"
R = D + "raw/"


def derived(
    name, scope, settings, files, outputs, models=("geometry",), module=None, extra=()
):
    base = read(LOG / "geometry" / "definition.json")["inputs"]
    inputs = [
        *base,
        C + "analysis.sh",
        C + "predict.py",
        *[C + x + ".py" for x in files],
        *extra,
    ]
    for k in models:
        for f in [
            "model.json",
            "chains.npz",
            "physical.npz",
            "diagnostics.json",
            "validation.json",
            "summary.csv",
        ]:
            inputs.append(D + k + "/" + f)
    return dict(
        scope="TIC 63082902. " + scope,
        settings=settings,
        inputs=inputs,
        parent=models[0],
        command="bash " + C + "analysis.sh " + (module or name),
        outputs={n.replace(".", "_"): n for n in outputs},
    )


def joint():
    return derived(
        "joint",
        "Kawahara+2026 Fig. 2 counterpart. Independent opaque radius and flux.",
        dict(
            draws=512,
            posterior="geometry",
            exposure_minutes=10,
            display_minutes=20,
            baselines="Conditional mean quadratic coefficients only. Retain correlated noise.",
            branches="Stratified conditional signs. AL nuisance draws from conditional Gaussian.",
            rv="Instrument offsets removed. Residuals standardized including posterior jitter.",
        ),
        ["joint_plot"],
        ["fig2.pdf", "fig2.png", "bins.csv", "residuals.json", "predictions.npz"],
        module="joint_plot",
    )


def run(key, plan):
    begin(key, plan)


BANDS = [
    "data/raw/slb5_refit_20261208/grid_ir.tar",
    "slb5_epochs/atmosphere.py",
    R + "ck*.fits",
]


def phase():
    return derived(
        "phase",
        "Kawahara+2026 Fig. 3 counterpart. Fixed amplitudes and a separate sector-wise diagnostic.",
        dict(
            draws=256,
            posterior="geometry",
            alpha=1.3,
            spectra="CK04 T1 4400 K, [M/H] -0.09, log g 4.6, CCM Av 0.09. Fixed DA at 11000 K log g 8.5 for the small WD counterterm.",
            data="SAP, TESS-SPOC S44-46 plus QLP S71-72. Exclude +/-0.25 d around asteroid. Ten-minute bins, equal sector weights, linear detrend, at least 3 sectors.",
            event_handling="Include conjunctions in Fig 3. Exclude +/-0.12 d from both for sector amplitudes and periodograms.",
            interpretation="Diagnostic only. No update to the fit.",
        ),
        ["phase", "spectra"],
        [
            "fig3.pdf",
            "fig3.png",
            "periods.pdf",
            "periods.png",
            "phase.json",
            "phase.npz",
            "phase_bins.csv",
            "sectors.csv",
        ],
        extra=BANDS,
    )


def variant(key):
    variations = dict(
        native=("--native", "Unbinned 600 and 200 s PRF cadences."),
        wide=(
            "--width 1.0",
            "Local quadratic windows out to 1 day on each side of conjunction.",
        ),
        pipeline=(
            "--phot pipeline",
            "TESS-SPOC PDCSAP S44-46 plus QLP SAP S71-72. An extraction sensitivity check.",
        ),
        gaia=(
            "--gaia-only",
            "Remove the published APOGEE and NEID RVs. Gaia DR4 AL and RV plus PRF TESS.",
        ),
    )
    opt, note = variations[key]
    s = read(LOG / "geometry" / "definition.json")
    settings = s["settings"].copy()
    for k in ("tic", "gaia_dr4"):
        settings.pop(k)
    seed = 63100003 + 1337 * list(variations).index(key)
    if key == "gaia":
        settings.update(
            rv="Only the 33 Gaia DR4 epochs. Ground velocity zero points and extra scatter are prior-only."
        )
    else:
        settings.update(photometry=note + " All other choices as in geometry.")
    settings.update(seed=seed, steps=100000, thin=25, variant=key)
    return dict(
        parent="geometry",
        scope="TIC 63082902. " + note + " Free depth, G fraction and opaque radius.",
        command=f"NUMBA_NUM_THREADS=8 bash {C}variant.sh {key} {opt} --warmup 7500 --chains 16 --n 100000 --thin 25 --order 12 --seed {seed}",
        settings=settings,
        inputs=s["inputs"] + [C + "variant.sh"],
        outputs=read(LOG / "geometry" / "names.json"),
    )


def signal():
    return derived(
        "signal",
        "Foreground passage predicted without a pulse. Signed photometric amplitudes.",
        dict(
            shape="Null fit parameter medians with fixed q1,q2=0.45,0.40 and R=0.75 Earth, normalized to unit peak. Compare 2 h and 2.64 h boxes.",
            statistic="Signed GLS, additive polynomial and fixed null OU plus jitter. Nominal standard errors, no search over timing.",
            controls="Identical local estimator at 138 common phase shifts. Require at least five usable events. Correlated. Not a calibrated false-alarm probability.",
        ),
        ["signal_check"],
        [
            "controls.json",
            "controls.pdf",
            "controls.png",
            "events.csv",
            "signals.csv",
            "timing.csv",
            "shifts.csv",
            "shift_events.csv",
            "other_shifts.json",
        ],
        models=("no_pulse",),
        module="signal_check",
    )


OPTICAL = BANDS + [R + "FUV.xml", R + "NUV.xml", R + "ztf_?.xml"]


def external():
    return derived(
        "external",
        "ZTF eclipse with local reference stars, Gaia epoch check, XP total fluxes and three GALEX GR6 catalogs.",
        dict(
            epoch="Fit excluding primary pulse signal. ZTF mid-exposure times in barycentric TDB. Full eclipse within 0.75 h. Night means. Include uncertainties of same-exposure reference medians.",
            ug="GR6 obsid 5475 has no FUV or NUV artifact and covers one short interval. AIS and MISMWS are flagged in FUV.",
            xp="Gaia DR3 sampled spectrum 336 to 1020 nm. Extend the red edge with CK04 normalized at 915–1000 nm. Test blackbody and flat Fnu tails.",
        ),
        [
            "external",
            "spectra",
            "fetch_field",
            "fetch_aux",
            "fetch_xp",
            "fetch_uv",
            "fetch",
        ],
        ["ztf.pdf", "ztf.png", "ztf_good.csv", "ztf_eclipse.csv", "checks.json"],
        models=("no_pulse",),
        extra=OPTICAL
        + [
            R + x
            for x in [
                "dr3_xp.csv",
                "dr3_xp.vot",
                "EPOCH_PHOTOMETRY.vot",
                "neighbors.csv",
                "galex_mis.xml",
                "guv.xml",
                "ztf.csv",
                "ztf_s*.csv",
                "mast/galex_cone.json",
                "mcat_*.fits.gz",
                "mcat_*.request.json",
                "ztf*.request.json",
                "dr3_xp*.request.json",
                "mast/galex_cone.json.request.json",
                "galex_mis.xml.request.json",
                "guv.xml.request.json",
                "EPOCH_PHOTOMETRY.vot.request.json",
            ]
        ],
    )


def thermal():
    return derived(
        "thermal",
        "External UV and eclipse consistency experiment using Gaia DR3 XP for the optical scale. No joint SED adoption.",
        dict(
            draws=8192,
            seed=63085901,
            uv="GALEX GR6 MIS observation 5475. 5% flux floors in quadrature. A_V = 0.09 fixed, compare 0 and 0.18. Alternate AIS and He.",
            optical="TESS depth, third light, mass and parallax from no_pulse. XP 3% scale allowance. ZTF with field correction.",
            inference="Propagate observational uncertainties to roots of the two-band equations. No additional priors or weights on T or R. No FUV activity in the fiducial case. Report failures.",
            validation="Independent SI photon integrals for TESS and G. Invert synthetic fluxes. Verify the radius reference.",
        ),
        ["spectra", "temperature"],
        [
            "colors.pdf",
            "colors.png",
            "thermal.json",
            "consistency.json",
            "solutions.csv",
            "propagation.npz",
        ],
        models=("no_pulse", "geometry", "native", "wide", "pipeline", "standard"),
        module="temperature",
        extra=OPTICAL
        + ["data/raw/slb5_refit_20261208/he-grid_v3.tar", D + "external/checks.json"],
    )


def koester():
    return derived(
        "koester",
        "Independent Koester grid check of the reported SED parameters and two-band inversions.",
        dict(
            spectra=45,
            mass=1.08,
            av=0.09,
            interpretation="Observed total optical scale from XP. Independent absolute surface calibration. No attempt to refit the published SED/PHOEBE posterior.",
            contamination="Required binary fraction from reported SED parameters. CROWDSAP is specific to TESS-SPOC.",
        ),
        ["spectra", "fetch", "fetch_koester", "koester"],
        ["koester.json", "koester.csv"],
        models=("no_pulse",),
        extra=OPTICAL
        + [
            D + "thermal/thermal.json",
            D + "external/checks.json",
            R + "koester/*.xml",
            R + "koester/*.request.json",
            R + "lightcurves/hlsp_tess-spoc*fits",
        ],
    )


def finite():
    plan = derived(
        "finite",
        "Check the inverted-transit approximation with an independent extended-source two-image integral.",
        dict(
            draws_per_model=128,
            angular_and_radial_nodes=16,
            exposure_nodes=16,
            scheme="Source-plane lens-centered rings. Visibility mask on both images at the opaque image-plane limb. Retard each star at every time node.",
            checks="Centered annulus for a uniform source, double-order subset, independent dense baseline marginalization. Hold other parameters fixed.",
        ),
        ["finite"],
        ["finite.json", "finite.csv"],
        models=("geometry", "standard", "large"),
    )
    plan["command"] += " --n 128 --temporal 16 --spatial 16"
    return plan


def radius():
    return derived(
        "radius",
        "Nuisance-marginalized likelihood at fixed opaque radii. Each extraction analyzed separately.",
        dict(
            draws=8192,
            steps=112,
            models="geometry and pipeline, 16 chains each",
            quantities="Average each normalized conditional density, using the flat radius prior and Simpson integration. Contrast 0.75, 1.05, 1.30 and 1.54 Earth radii.",
            checks="Repeat with half as many intervals, validate quantiles against sampled radii, report between-chain numerical error, test area and stellar priors by reweighting.",
        ),
        ["radius"],
        [
            "ratios.json",
            "prior_checks.csv",
            "marginal.csv",
            "pulses.npz",
            "radius.pdf",
            "radius.png",
        ],
        models=("geometry", "pipeline", "standard", "large"),
        extra=[D + "joint/bins.csv", D + "thermal/thermal.json"],
    )


def absolute_plan(name):
    from .absolute import VARIANTS

    constrained, lc, scale = VARIANTS[name]
    seed = 63189908 + list(VARIANTS).index(name) * 1907
    files = read(LOG / "geometry" / "definition.json")["inputs"] + OPTICAL
    files += [
        C + n
        for n in (
            "analysis.sh",
            "absolute.sh",
            "absolute.py",
            "absolute_review.py",
            "spectra.py",
            "predict.py",
            "temperature.py",
        )
    ]
    files += [D + "external/checks.json"]
    s = read(LOG / "geometry" / "definition.json")["settings"]
    for key in ["tic", "gaia_dr4"]:
        s.pop(key)
    if lc == "pipeline":
        s["photometry"] = (
            "PDCSAP plus QLP SAP in 0.55-day windows. Same timing, OU and baseline treatment. Shared exposures."
        )
    s.update(
        model=name,
        seed=seed,
        fuv="GR6 GALEX 5475. Gaussian linear flux with extra 5% calibration error in quadrature. Assume WD supplies all FUV. No NUV or ZTF likelihood.",
        optical="Condition on Gaia DR3 XP total TESS and G fluxes, with a shared log-scale error. Only TESS third light. The full light curves enter once.",
        scale_width=scale,
        constrained=constrained,
        Av=0.09,
        spectrum="One DA surface, log-uniform T2 from 3000 to 40000 K, logg grid 6.5 to 9.5. Emitting and opaque radii equal.",
        radius="Montreal thick-H cooling relation"
        if constrained
        else "Uniform 0.05 to 2.8 Earth before gravity cuts",
        validation="Independent XP and FUV projection, logit and physical Jacobians, log posterior components and baseline covariance. Compare exposure orders, RV and sky paths.",
    )
    return dict(
        scope="TIC 63082902. XP-conditioned common-radius DA fit. Variant "
        + name
        + ". Hold out the NUV.",
        parent="external",
        inputs=files,
        settings=s,
        outputs=read(LOG / "geometry" / "names.json"),
        command=f"NUMBA_NUM_THREADS=8 bash {C}absolute.sh {name} --seed {seed} --chains 16 --warmup 7500 --n 100000 --thin 25",
    )


def leverage():
    plan = derived(
        "leverage",
        "Fixed-radius sensitivity to the eight foreground passages.",
        dict(
            draws=8192,
            steps=56,
            omit="One foreground window or all foreground windows in one sector at a time. Retain every secondary.",
            method="Reweight the nuisance posterior by the reduced TESS likelihood divided by the full integral over a flat radius prior.",
            checks="Compare all-data log ratios with 112-step results. Monitor raw ESS, chain MC errors and generalized Pareto tail k.",
        ),
        ["leverage"],
        ["omit.csv", "leverage.json"],
        models=("geometry", "pipeline"),
        extra=[D + "radius/ratios.json"],
    )
    plan["command"] = (
        "NUMBA_NUM_THREADS=8 " + plan["command"] + " --draws 8192 --steps 56"
    )
    return plan


def closure():
    plan = derived(
        "closure",
        "Confront the DA radius with phase and stellar constraints, maintaining common estimators.",
        dict(
            draws=2048,
            projection="Use exactly the same signed GLS weights as the forced photometry. Actual timestamps and contiguous exposure integration. No extra likelihood.",
            priors="Replace R1 Gaussian by a log g1 prior centered at 4.60 with sigma 0.02, 0.06 or 0.10, keep M1 and physical support. Include log(2/(ln(10)*R1)) for the change of density.",
            temperature="Check CK04 TESS and NUV surface flux at fixed [M/H]=-0.09, log g=4.6. Does not update the fit.",
            validation="Monitor ESS, maximum weight, Pareto tail and smoothed-weight changes. Validate the stacked linear weights against direct GLS.",
        ),
        ["closure", "signal_check", "spectra", "radius"],
        [
            "mass_radius.pdf",
            "mass_radius.png",
            "priors.csv",
            "primary_flux.json",
            "amplitudes.csv",
        ],
        models=(
            "common",
            "common_track",
            "common_flexible",
            "common_pipeline",
            "geometry",
            "pipeline",
            "standard",
            "large",
            "no_pulse",
        ),
        extra=OPTICAL + [D + "signal/signals.csv"],
    )
    plan["command"] = "NUMBA_NUM_THREADS=8 " + plan["command"] + " --n 2048"
    return plan


def forecast():
    plan = derived(
        "forecast",
        "Forecast both apparent conjunctions and potential UV spectroscopy diagnostics.",
        dict(
            clock="BJD TDB. Reference geometry posterior. Events from 20 December 2026 through 31 December 2027 UTC. Propagate period and epoch jointly. Geocenter UTC illustrative only.",
            contact="Geometrical secondary contacts, circular discs, apparent Keplerian separation, no drift.",
            RV="K2=K1*M1/M2. Verify the mass function against the orbital elements. No line identification or flux sensitivity assumption.",
        ),
        ["forecast"],
        ["ephemeris.json", "events.csv"],
        models=("geometry", "pipeline", "gaia", "common", "common_track"),
    )
    plan["command"] = "NUMBA_NUM_THREADS=8 " + plan["command"]
    return plan


def replication():
    from .replication import COMMANDS, FITS
    from .replay import files, records

    inputs = [
        C + k
        for k in (
            "__init__.py",
            "common.py",
            "run.sh",
            "replication.py",
            "replay.py",
            "imports.json",
        )
    ]
    for key in COMMANDS:
        first, _ = records(key)
        inputs.extend(
            [
                "mceg/products/tic63082902_" + key + ".json",
                "mceg/trials/" + first["trial_id"] + "/*.json",
            ]
        )
        inputs += list(files(key)) + list(files(key, outputs=True))
    for key in FITS:
        inputs.extend(
            D + key + "/" + f
            for f in (
                "model.json",
                "diagnostics.json",
                "validation.json",
                "chains.npz",
                "physical.npz",
                "summary.csv",
            )
        )
    return dict(
        scope="TIC 63082902. Offline reproduction of measurements and the three figures. Recompute posterior summaries.",
        parent="geometry",
        settings=dict(
            fits=", ".join(FITS),
            recovery=", ".join(COMMANDS),
            checks="Programmed comparison of numerical tables, posterior summaries, mass functions, branches, common fluxes, figures and arrays. Each figure in its own scratch root.",
            supplement="Import-only dependencies and package markers documented in imports.json, including inspect_secondary for the pixel stages. Existing starts remain intact.",
            limit="Same local Python and external packages, including Poppler. Uses the original geometry posterior to regenerate figures. No re-acquisition or sampler reruns.",
        ),
        inputs=inputs,
        outputs={"recovery": "recovery.json", "fits": "fits.csv"},
        command="bash " + C + "run.sh replication",
    )


def report():
    from .replication import FITS

    observed = [
        "measurements",
        "pixels",
        "joint",
        "phase",
        "signal",
        "finite",
        "radius",
        "leverage",
        "external",
        "thermal",
        "koester",
        "forecast",
        "closure",
        "replication",
    ]
    inputs = [
        C + name
        for name in (
            "figures.tex",
            "note.tex",
            "layout.tex",
            "note.sh",
            "report_plot.py",
        )
    ]
    inputs += [
        R + "skydex-v1.0.0-REPORT.md",
        R + "motherway.pdf",
        R + "motherway.pdf.request.json",
        R + "gaia_source.csv",
        R + "mast/tic.json",
    ]
    for name in [*FITS, *observed]:
        for f in read(LOG / name / "names.json").values():
            if f.endswith((".pdf", ".json", ".csv")) and f != "acceptance.csv":
                inputs.append(D + name + "/" + f)
    return dict(
        scope="TIC 63082902. Exploratory Japanese research note and two-page figure sheet.",
        settings=dict(
            reference="Kawahara et al. 2026, arXiv:2612.16695v1 Figures 1 to 3. Primary joint plot from geometry. Same TESS data for sensitivity analyses.",
            comparison="Motherway et al. 2026, arXiv:2601.14378v2 Table 2. SkyDex Candidate A v1.0.0 REPORT.md extracted from the public release zip with SHA-256 4137dcb0a6f6e57bdf3bb426dfd380412d52afe5daf740c1f906ee94495d302a.",
            engine="upLaTeX and dvipdfmx with HaranoAji Japanese fonts. TeX source includes rounded assertions for review. Report script draws the signed comparison from tables.",
            interpretation="Conditional radius discrepancy. No physical identification of an inflated WD, no companion structure or manuscript adoption.",
        ),
        parent="replication",
        command="bash " + C + "note.sh",
        inputs=inputs,
        outputs=dict(
            note="tic63082902.pdf",
            figures="tic63082902_figures_1-3.pdf",
            comparison_pdf="pulse_comparison.pdf",
            comparison_png="pulse_comparison.png",
        ),
    )


def comparison():
    """Three-page counterpart of the TIC 52869343 report, using the common DA fit."""
    cfg = derived(
        "comparison",
        "Three-page report. Field and pulse positions, joint predictions, folded phase curve, aperture checks and DA table.",
        dict(
            reference="Kawahara et al. 2026, arXiv:2612.16695v1 Figures 1 to 3. Layout after mceg/evidence/20261220/tic52869343/tic52869343_report.pdf, SHA-256 0dd744ca6ab114acd5f6312ef25972b13fd1c75fb03c5bdfdf06a89ad2a47cdd. Only TIC 63082902 supplies measurements.",
            posterior="common, PRF and independent RV zero points. Free common radius, XP scale and single FUV likelihood. 64000 retained draws. No mass-radius constraint.",
            figures="8 foreground positions with 67 injections per event. 512 predictions for Figure 2. Table 1 uses the full chains. Use 10-minute exposures for curves and 20-minute bins for display.",
            phase="256 draws. Fixed intrinsic binary prediction with CK04 4400 K and DA 11000 K log g 8.5, alpha 1.3. SAP from TESS-SPOC S44-46 and QLP S71-72, excluding the asteroid window. Fold including conjunctions in 220 and 44 bins centred on primary with equal sector weights and linear trends.",
            uncertainty="Sector jackknife for the fold. Project both data and templates off each sector baseline and fit four common harmonics. Mask +/-1 day per conjunction for time-series fits except as labelled. Bootstrap five sectors 20000 times. Exact sign scores require independent symmetric sectors. Diagnostic only.",
            reference_radius="Motherway et al. 2026, arXiv:2601.14378v2 Table 2. Show limits from the independent-light fits as alternative conditional estimates. Physical inflation remains open.",
            engine="pdfLaTeX. Four vector plates and two independent reproduction routes via the TeX file or the staged inputs.",
        ),
        ["joint_plot", "spectra", "phase", "brief_data", "brief_plot", "brief_report"],
        [
            "amplitudes.csv",
            "beaming.json",
            "custom_220.csv",
            "custom_44.csv",
            "intrinsic.npz",
            "joint_bins.csv",
            "joint_da.npz",
            "orbit.json",
            "positions.csv",
            "posterior.csv",
            "sap_220.csv",
            "sap_44.csv",
            "selection.csv",
            *[
                "tic63082902_" + f + "." + ext
                for f in (
                    "centroid_offsets",
                    "joint_fit_orbit_inset",
                    "phasecurve_prediction",
                    "phasecurve_checks",
                )
                for ext in ("pdf", "png")
            ],
            "tic63082902_report.tex",
            "tic63082902_report.pdf",
        ],
        models=("common",),
        extra=[
            *BANDS,
            C + "imports.json",
            *read(C + "imports.json")["model"],
            C + "brief.tex",
            C + "brief_report.sh",
            R + "mast/tic.json",
            R + "motherway.pdf",
            R + "motherway.pdf.request.json",
            R + "skydex-v1.0.0-REPORT.md",
            *[
                D + "pixels/" + i
                for i in (
                    "field.npz",
                    "differences.npz",
                    "centroids.csv",
                    "pixels.json",
                    "asteroid.json",
                )
            ],
            *[
                D + i + "/summary.csv"
                for i in (
                    "geometry",
                    "pipeline",
                    "common_pipeline",
                    "common_flexible",
                    "common_track",
                )
            ],
            D + "closure/primary_flux.json",
            D + "closure/amplitudes.csv",
            D + "signal/signals.csv",
        ],
    )
    cfg["command"] = "NUMBA_NUM_THREADS=8 bash " + C + "brief_report.sh"
    return cfg

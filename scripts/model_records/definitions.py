"""Authored definitions for both epoch-astrometry fits. Run via generate.py."""

import sympy as sp
from mceg.symbolic import from_sympy


def ref(key):
    return {"id": key, "revision": "1"}


def equality(name, rhs):
    return from_sympy(sp.Eq(sp.Symbol(name), rhs, evaluate=False)).model_dump()


# Alias, LaTeX, unit, meaning. Values of the scalar parameters are fields of p.
PARAMETERS = [
    ("m1", "M_1", "M_sun", "Primary mass"),
    ("m2", "M_2", "M_sun", "White dwarf mass"),
    ("r1", "R_1", "R_sun", "Primary radius"),
    ("t1", "T_1", "K", "Primary effective temperature"),
    ("t2", "T_2", "K", "White dwarf effective temperature"),
    ("period", "P", "d", "Orbital period"),
    ("parallax", r"\varpi", "mas", "True parallax"),
    ("gamma", r"\gamma", "km/s", "Systemic radial velocity"),
    ("third", "l_3", "1", "TESS third_light relative to binary flux"),
    ("q1", "q_1", "1", "First triangular limb-darkening coordinate"),
    ("q2", "q_2", "1", "Second triangular limb-darkening coordinate"),
]
INPUTS = [
    ("GM", r"\mathcal G", "au^3/d^2/M_sun", "Gravitational constant in orbital units"),
    ("time", "t", "d", "Barycentric reception time in BTJD"),
    ("theta", r"\theta", "rad", "Gaia scan angle"),
    ("pf", "f_\\pi", "1", "Parallax factor along scan"),
    ("y_al", "y_A", "mas", "Gaia CCD AL minus proper motion origin and mean bias terms"),
    ("y_rv", "y_R", "km/s", "Measured radial velocities"),
    ("y_phot", "y_T", "1", "One plus the binned relative TESS flux deviations"),
    ("err", r"\sigma", "1", "TESS errors before any fitted rescaling"),
    ("err_rv", r"\sigma_R", "km/s", "Radial velocity errors"),
    ("err_al", r"\sigma_A", "mas", "Along-scan uncertainties"),
    ("design", "H", "mas", "Prior-scaled nuisance design at the astrometric epochs"),
    ("exposure", r"\Delta t", "d", "TESS exposure duration"),
]
DERIVED = [
    ("p", "p", "mixed", "Bounded parameter dictionary in fit_definition.json coordinates"),
    ("jac", "J", "1", "Log absolute determinant of the unconstrained-to-bounded transform"),
    ("r2", "R_2", "R_sun", "White dwarf radius"),
    ("logg", r"\log g_2", "dex", "Log10 white dwarf surface gravity in cgs"),
    ("star_G", "S_{1G}", "photon flux", "Primary G surface photon flux"),
    ("star_T", "S_{1T}", "photon flux", "Primary TESS surface photon flux"),
    ("wd_G", "S_{2G}", "photon flux", "DA white dwarf G surface photon flux"),
    ("wd_T", "S_{2T}", "photon flux", "DA white dwarf TESS surface photon flux"),
    ("f_g", "f_G", "1", "G companion to primary flux ratio"),
    ("f_tess", "f_T", "1", "TESS companion to primary flux ratio"),
    ("beta_g", r"\beta_G", "1", "G companion light fraction"),
    ("dilution", "D", "1", "TESS total flux in primary units"),
    ("depth", r"\delta_2", "ppm", "Nominal full secondary eclipse depth before QLP scaling"),
    ("a_au", "a", "au", "Relative semimajor axis"),
    ("B", "B", "1", "Companion mass fraction"),
    ("a1", "a_1", "au", "Primary semimajor axis"),
    ("orbit", "u", "1", "Kepler position in units of semimajor axis, north, east, receding"),
    ("x1", "x_1", "au", "Apparent primary barycentric position"),
    ("x2", "x_2", "au", "Apparent companion barycentric position"),
    ("proj1", "s_1", "1", "Primary AL projection divided by one au"),
    ("proj2", "s_2", "1", "Companion AL projection divided by one au"),
    ("al_orbit", "o", "mas", "Orbital part of the along-scan photocentre"),
    ("al_mean", r"\mu_A", "mas", "Along-scan prediction per inclination sign"),
    ("rv_mean", r"\mu_R", "km/s", "Primary radial velocity prediction"),
    ("u1", "u_1", "1", "Linear limb-darkening coefficient"),
    ("u2", "u_2", "1", "Quadratic limb-darkening coefficient"),
    ("curve", "L", "1", "Exposure-averaged unscaled relative light curve"),
    ("mu", r"\mu_T", "1", "Photometric mean at the measured times"),
    ("sigma", r"\sigma_T", "1", "Photometric errors after instrument scaling"),
    ("amp", "A", "1", "Per-instrument red noise amplitude"),
    ("tau", r"\tau", "d", "Per-instrument red noise timescale"),
    ("lp", r"\ell_+", "1", "Marginal Gaia log likelihood for positive cos i"),
    ("lm", r"\ell_-", "1", "Marginal Gaia log likelihood for negative cos i"),
    ("phot", r"\ell_T", "1", "Sum of marginal event log likelihoods"),
    ("rv", r"\ell_R", "1", "RV log likelihood"),
    ("al", r"\ell_A", "1", "Inclination-averaged Gaia log likelihood"),
    ("prior", r"\ell_p", "1", "Bounded-coordinate log prior up to a constant"),
    ("logpost", r"\ell", "1", "Unnormalized posterior log density in bounded coordinates"),
    ("U", "U", "1", "NUTS potential in unconstrained coordinates"),
]

QUANTITIES = {}
ROLES = {}
for role, rows in [
    ("parameter", PARAMETERS),
    ("input", INPUTS),
    ("derived", DERIVED),
    ("unknown", [("z", "z", "1", "Unconstrained sampling vector")]),
]:
    for key, latex, unit, description in rows:
        ROLES[key] = role
        QUANTITIES[key] = dict(latex=latex, unit=unit, description=description)


def definitions(case):
    """Return definitions, with local equation symbols mapped to shared quantities."""
    equations, relations = [], []
    slb5 = case.name == "SLB5"

    def add(key, text, aliases, *, kind="equation", **definition):
        symbols = {s: QUANTITIES[name] for s, name in aliases.items()}
        equations.append(
            dict(**ref(key), description=text, scope="DA epoch fit", symbols=symbols, **definition)
        )
        relations.append(dict(id=key, equation=ref(key), role=text, kind=kind, quantities=aliases))

    def boundary(key, names, latex, text, kind="equation"):
        add(key, text, {s: s for s in names.split()}, kind=kind, latex=latex)

    def scalar(key, output, rhs):
        names = sorted({s.name for s in rhs.free_symbols} | {output})
        add(
            key,
            QUANTITIES[output]["description"],
            {s: s for s in names},
            sympy=equality(output, rhs),
        )

    # Only the scalar part uses executable mathematical definitions.
    GM, m1, m2, period, a_au, B = sp.symbols("GM m1 m2 period a_au B")
    r1, r2, wd_G, wd_T, star_G, star_T = sp.symbols("r1 r2 wd_G wd_T star_G star_T")
    f_g, f_tess, beta_g, third, dilution = sp.symbols("f_g f_tess beta_g third dilution")
    parallax, proj1, proj2, pf, al_orbit = sp.symbols("parallax proj1 proj2 pf al_orbit")
    q1, q2 = sp.symbols("q1 q2")
    lp, lm, phot, rv, al, prior, logpost, jac = sp.symbols("lp lm phot rv al prior logpost jac")

    boundary(
        "transform",
        "z p jac",
        r"b=c+s z,\quad p=l+w\,\mathrm{sigmoid}(b),\quad J=\sum_i\log(w_i s_i\,\mathrm{sigmoid}(b_i)\,\mathrm{sigmoid}(-b_i))",
        "Bounds, nominal values and local scales from specifications. The logit centre and derivative match those values.",
    )
    boundary(
        "parameters",
        "p " + " ".join(row[0] for row in PARAMETERS),
        r"(M_1,M_2,R_1,T_1,T_2,P,\varpi,\gamma,l_3,q_1,q_2)=p[\mathrm{fields}]",
        "Select named fields from p. Orbital angles, h, k, cosi and log noise parameters below are also fields of p.",
    )
    scalar(
        "kepler_scale", "a_au", (GM * (m1 + m2) * (period / (2 * sp.pi)) ** 2) ** sp.Rational(1, 3)
    )
    scalar("mass_fraction", "B", m2 / (m1 + m2))
    scalar("primary_axis", "a1", a_au * B)
    boundary(
        "kepler",
        "p period time orbit",
        r"F-h\sin F+k\cos F=\lambda_0+2\pi(t-t_0)/P,\quad u=\mathcal R(\Omega,i)\,u_{\rm plane}(F,h,k)",
        "h=e cos omega and k=e sin omega. Ten Newton steps. SLB6 photometry uses the same forward solve with an implicit derivative.",
    )
    boundary(
        "light_time",
        "orbit time a1 a_au B x1 x2",
        r"x_1=a_1 u(t_1),\quad x_2=-a(1-B)u(t_2),\quad t_j=t-x_{j,z}(t_j)/c",
        "Three fixed-point updates per component starting at reception time.",
    )
    boundary(
        "radius5" if slb5 else "radius6",
        "m2 t2 r2",
        r"R_2=\exp\mathcal I_{M,\log T}(\log R_{\rm CO,H};M_2,\log T_2)",
        "Thick-H cooling tracks, log radius first in log temperature then in mass. "
        + ("Grid to 1.20 solar masses." if slb5 else "Extended grid to 1.30 solar masses."),
    )
    boundary(
        "gravity",
        "m2 r2 logg",
        r"\log g_2=\log_{10}(G M_2/R_2^2)_{\rm cgs}",
        "Solar units converted to cgs.",
    )
    boundary(
        "spectra",
        "t1 t2 logg wd_G wd_T star_G star_T",
        r"S_{1b}=\mathcal B_b(T_1),\quad S_{2b}=\exp\mathcal I_b(T_2,\log g_2),\quad b\in\{G,T\}",
        "Band-integrated primary blackbody and DA log surface photon flux interpolation within the grid.",
    )
    scalar("gaia_ratio", "f_g", (r2 / r1) ** 2 * wd_G / star_G)
    scalar("tess_ratio", "f_tess", (r2 / r1) ** 2 * wd_T / star_T)
    scalar("light_fraction", "beta_g", f_g / (1 + f_g))
    scalar("dilute", "dilution", (1 + f_tess) * (1 + third))
    scalar("full_eclipse", "depth", 10**6 * f_tess / dilution)
    scalar("linear_ld", "u1", 2 * sp.sqrt(q1) * q2)
    scalar("quadratic_ld", "u2", sp.sqrt(q1) - 2 * sp.sqrt(q1) * q2)
    boundary(
        "photometry",
        "time exposure x1 x2 r1 r2 m2 u1 u2 f_tess dilution curve",
        r"R_E^2=4GM_2|x_{1z}-x_{2z}|/c^2,\quad L=1+\left\langle D^{-1}\begin{cases}2d(R_E)-d(R_2)&x_{1z}>x_{2z}\\-f_T O&\mathrm{otherwise}\end{cases}\right\rangle_{\Delta t}",
        "d is the quadratic limb-darkened blocked fraction at projected separation in primary radii. O is the occulted fraction of a uniform WD. 15 Gauss nodes and order 40.",
    )
    if slb5:
        boundary(
            "qlp",
            "curve p err mu sigma amp tau",
            r"\mu_T=1+e^{b_s}(L-1),\quad \sigma_T=e^{b_e}\sigma,\quad (A,\tau)=\exp(b_A,b_\tau)",
            "QLP has four separate log parameters for signal, error, red amplitude and timescale. PDCSAP uses zero signal and error log scales and its own red terms.",
        )
    else:
        boundary(
            "pdcsap",
            "curve p err mu sigma amp tau",
            r"\mu_T=L,\quad\sigma_T=\sigma,\quad(A,\tau)=\exp(b_A,b_\tau)",
            "PDCSAP only. Shared red amplitude and timescale across windows.",
        )
    boundary(
        "windows",
        "time p mu sigma amp tau y_phot phot",
        r"\ell_T=\sum_w\log\mathcal N(y_T;\mu_T,\mathrm{diag}(\sigma_T^2+j_T^2)+A^2e^{-|t_i-t_j|/\tau}+0.02^2XX^\top)_w",
        "Independent windows with OU noise and integrated quadratic baseline. X has rows mu_T times (1, dt, dt squared) in days from window centre.",
        "distribution",
    )
    boundary(
        "velocity",
        "time orbit gamma a1 rv_mean",
        r"\mu_R=\gamma+a_1\dot u_z(t_1)\,C_{\rm au/d}",
        "Receding positive at primary emission time, converted to km/s.",
    )
    boundary(
        "spectroscopy",
        "p y_rv rv_mean err_rv rv",
        r"\ell_R=\sum_i\log\mathcal N(y_{R,i};\mu_{R,i},\sigma_{R,i}^2+\exp(2b_R))",
        "Independent RVs with additive jitter exp(log_rv_jitter).",
        "distribution",
    )
    boundary(
        "projection",
        "theta x1 x2 proj1 proj2",
        r"s_j=(x_{j,N}\cos\theta+x_{j,E}\sin\theta)/(1\,\mathrm{au})",
        "Evaluate on each AL scan for each inclination sign.",
    )
    scalar("photocentre", "al_orbit", parallax * ((1 - beta_g) * proj1 + beta_g * proj2))
    scalar("astrometric_mean", "al_mean", parallax * pf + al_orbit)
    boundary(
        "epochs",
        "p al_mean err_al design y_al lp lm",
        r"\ell_\pm=\log\mathcal N(y_A;\mu_A(\pm|\cos i|),\mathrm{diag}(\sigma_A^2+j_w^2)+j_c^2\,{\bf 1}_{\rm same\ transit}+HH^\top)",
        "White and common-transit jitter. H integrates two position and two proper motion corrections, colour and parallax bias (0.02 mas). No catalogue orbital term.",
        "distribution",
    )
    scalar("inclination", "al", sp.log((sp.exp(lp) + sp.exp(lm)) / 2))
    extra = r"+g(b_{A,Q},0.003)-(b_e^2+b_s^2)/(2\cdot0.1^2)" if slb5 else ""
    boundary(
        "prior5" if slb5 else "prior6",
        "p m1 r1 t1 t2 third prior",
        r"\ell_p=-\tfrac12\sum_{v=M_1,R_1,T_1}[(v-\bar v)/s_v]^2-\tfrac12(l_3/0.03)^2-\log T_2+\sum_i g(b_i,s_i)"
        + extra,
        "Independent primary Gaussians from the input manifest. g(b,s)=b-0.5(exp(b)/s)^2 for log RV, photometric, red, white AL and transit AL amplitudes with scales 1, .001, .002, .1 and .1. Other coordinates flat within fit bounds. "
        + (
            "QLP adds a half-normal red amplitude and two Gaussian log scales."
            if slb5
            else "No QLP terms."
        ),
        "distribution",
    )
    scalar("posterior", "logpost", phot + rv + al + prior)
    scalar("potential", "U", -logpost - jac)
    return equations, relations

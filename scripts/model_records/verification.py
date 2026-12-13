"""Independent reference identities and tests against the actual saved-draw evaluations."""

import math

import sympy as sp
from mceg.connections import Connection, check_connection, compose_relations
from mceg.symbolic import to_sympy

from .cases import digest
from .definitions import equality


def connections():
    """References in model aliases. Do not derive these from the Equation records."""
    r1, r2, wd_G, wd_T, star_G, star_T = sp.symbols("r1 r2 wd_G wd_T star_G star_T")
    parallax, proj1, proj2, pf, third = sp.symbols("parallax proj1 proj2 pf third")
    lp, lm, phot, rv, prior, jac = sp.symbols("lp lm phot rv prior jac")
    m1, m2, GM, period = sp.symbols("m1 m2 GM period")
    g1, g2, t1, t2 = r1**2 * star_G, r2**2 * wd_G, r1**2 * star_T, r2**2 * wd_T
    orbit = parallax * (g1 * proj1 + g2 * proj2) / (g1 + g2)
    al_chain = "gaia_ratio light_fraction photocentre"

    def test(key, relations, output, rhs):
        return Connection(id=key, relations=relations.split(), expected=equality(output, rhs))

    return [
        test(
            "primary_orbit",
            "kepler_scale mass_fraction primary_axis",
            "a1",
            m2 * (GM * period**2 * (m1 + m2) / (4 * sp.pi**2)) ** sp.Rational(1, 3) / (m1 + m2),
        ),
        test("g_light_to_orbit", al_chain, "al_orbit", orbit),
        test(
            "orbital_and_annual", al_chain + " astrometric_mean", "al_mean", parallax * pf + orbit
        ),
        test(
            "tess_full_depth",
            "tess_ratio dilute full_eclipse",
            "depth",
            10**6 * t2 / ((t1 + t2) * (1 + third)),
        ),
        test(
            "inclination_to_potential",
            "inclination posterior potential",
            "U",
            -phot - rv - prior - jac - sp.log((sp.exp(lp) + sp.exp(lm)) / 2),
        ),
    ]


LIMITS = {
    "axis_au": 1e-12,
    "fraction_g": 1e-12,
    "ratio_g": 1e-12,
    "ratio_tess": 1e-12,
    "orbit_mas": 1e-12,
    "depth_ppm": 1e-8,
    "inclination_loglike": 1e-8,
    "potential": 1e-8,
    "saved_potential": 1e-8,
}


def evaluate(expr, values):
    # Only the two along-scan position series are vectors. Evaluate scalar
    # coefficients at high precision, without generating or executing code.
    subs = {s: values[s.name] for s in expr.free_symbols}
    return float(expr.evalf(32, subs=subs))


def verify(contract, model, case, draws, config):
    sample = draws[case.name]
    shape = sample["sample_shape"]
    if (
        draws["platform"] != "cpu"
        or not draws["x64"]
        or sample["case"] != config["case"]
        or sample["file"] != str(case.folder / "nuts_gpu_samples.npz")
        or sample["sha256"] != digest(sample["file"])
        or (sample["n_windows"], sample["n_rv"], sample["n_al"])
        != (sum(case.windows), case.rv, case.al)
        or shape != [4, 2750 if case.name == "SLB5" else 2000, case.parameters]
        or [(r["chain"], r["draw"]) for r in sample["rows"]]
        != [(i, shape[1] - 1) for i in range(shape[0])]
    ):
        raise ValueError(f"Unexpected draw set for {case.name}")
    expr = {}
    for test in connections():
        report = check_connection(contract, model, test)
        if report["status"] != "PASS":
            raise ValueError(report)
        output = to_sympy(test.expected).lhs.name
        expr[output] = compose_relations(contract, model, test.relations, output)
    for key, output in [
        ("light_fraction", "beta_g"),
        ("gaia_ratio", "f_g"),
        ("tess_ratio", "f_tess"),
        ("inclination", "al"),
    ]:
        expr[output] = compose_relations(contract, model, [key], output)

    x, y = sp.symbols("proj1 proj2")
    poly = sp.Poly(expr["al_orbit"], x, y)
    if set(poly.monoms()) != {(0, 1), (1, 0)}:
        raise ValueError("AL must be a homogeneous linear combination of apparent positions")
    maximum = dict.fromkeys(LIMITS, 0.0)
    swapped = 0.0

    def compare(key, a, b):
        err = abs(a - b)
        if not math.isfinite(err) or err > LIMITS[key]:
            raise ValueError(f"{case.name} {key} failed with absolute error {err}")
        maximum[key] = max(maximum[key], err)

    for row in sample["rows"]:
        v = dict(row, GM=draws["GM"], lp=row["al_branches"][0], lm=row["al_branches"][1])
        compare("axis_au", evaluate(expr["a1"], v), v["B"] * v["a_au"])
        for key, field in [
            ("fraction_g", "beta_g"),
            ("ratio_g", "f_g"),
            ("ratio_tess", "f_tess"),
            ("depth_ppm", "depth"),
            ("inclination_loglike", "al"),
            ("potential", "U"),
        ]:
            compare(key, evaluate(expr[field], v), v[field])
        compare("saved_potential", v["U"], v["saved_U"])
        a, b = (evaluate(poly.coeff_monomial(term), v) for term in (x, y))
        for suffix in ("", "_neg"):
            p1s, p2s, obs = (v[name + suffix] for name in ("proj1", "proj2", "al_orbit"))
            if len(p1s) != case.al:
                raise ValueError("Missing along-scan evaluations")
            for p1, p2, al in zip(p1s, p2s, obs, strict=True):
                compare("orbit_mas", a * p1 + b * p2, al)
                wrong = v["parallax"] * (p1 + v["f_tess"] * p2) / (1 + v["f_tess"])
                swapped = max(swapped, abs(wrong - al))
    if swapped <= LIMITS["orbit_mas"]:
        raise ValueError("The wrong-band control did not distinguish TESS from G")
    return dict(
        model=case.model,
        case=sample["case"],
        jax=draws["jax"],
        platform="cpu",
        x64=True,
        sympy=sp.__version__,
        samples=sample["file"],
        sha256=sample["sha256"],
        sample_shape=shape,
        last_draw_index_zero_based=shape[1] - 1,
        chains=shape[0],
        al_ccds_per_sign_per_chain=case.al,
        cosi_signs=[1, -1],
        saved_preflight_checks=sample["saved_preflight_checks"],
        identities=[c.id for c in connections()],
        tolerance=LIMITS,
        max_absolute_error=maximum,
        wrong_band_max_error_mas=swapped,
    )

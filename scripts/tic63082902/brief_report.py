"""Build the comparison report from the numerical tables and the four plates."""

import argparse
import csv
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from . import SID, TIC, WORK
from .common import read

R = r"$R_\odot$"
M = r"$M_\odot$"
RE = r"$R_\oplus$"
V = r"km s$^{-1}$"
U = r"$\mu$as"
GROUPS = {
    "Orbit and astrometry": [
        ("period", "Orbital period, $P$", "d", 7),
        ("t_front", "Primary conjunction at cycle 0, $T_0$", "BTJD", 5),
        ("e", "Eccentricity, $e$", "---", 5),
        ("i_offset", r"Departure from edge-on, $\vert i-90^\circ\vert$", "deg", 3),
        ("a", "Relative semimajor axis, $a$", "au", 5),
        ("K", "RV semi-amplitude, $K_1$", V, 3),
        ("gaia", r"Gaia zero point, $\gamma_{\rm Gaia}$", V, 2),
        ("apogee", r"APOGEE zero point, $\gamma_{\rm APOGEE}$", V, 2),
        ("neid", r"NEID zero point, $\gamma_{\rm NEID}$", V, 3),
        ("mass_function", "Mass function, $f(M)$", M, 4),
        ("photocentre", r"Photocentre semimajor axis, $\alpha$", "mas", 4),
        ("parallax", r"Parallax, $\varpi$", "mas", 4),
        ("parallax_distance", "Distance, $d$", "pc", 2),
    ],
    "Luminous star and companion": [
        ("m1", "Stellar mass, $M_1$", M, 3),
        ("r1", "Stellar radius, $R_1$", R, 3),
        ("m2", "White dwarf mass, $M_2$", M, 3),
        ("rwd_solar", "White dwarf radius, $R_2$", R, 5),
        ("rwd", "White dwarf radius, $R_2$", RE, 3),
        ("T2", "White dwarf effective temperature, $T_2$", "K", 0),
        ("logg2", r"White dwarf surface gravity, $\log_{10}g_2$", "cgs", 3),
        ("r_model", r"Predicted radius at $M_2,T_2$, $R_{\rm th}$", RE, 3),
        ("radius_ratio", r"Radius relative to prediction, $R_2/R_{\rm th}$", "---", 2),
    ],
    "Conjunctions and fluxes": [
        ("b", "Primary impact parameter, $b$", "---", 3),
        ("duration_hours", "Approximate crossing time", "h", 2),
        ("secondary_phase", "Secondary conjunction phase", "cycles", 5),
        ("lens", "Lensing contribution at primary conjunction", "ppm", 0),
        ("shadow", "White dwarf transit contribution", "ppm", 0),
        ("peak", "Net primary brightening", "ppm", 0),
        ("d_ppm", "Predicted secondary eclipse depth", "ppm", 0),
        ("T_ratio_ppm", "TESS flux ratio, $F_2/F_1$", "ppm", 0),
        ("G_ratio_ppm", "Gaia $G$ flux ratio, $F_2/F_1$", "ppm", 0),
    ],
    "Noise and dilution": [
        ("noise_gaia", "Gaia RV jitter", V, 2),
        ("noise_ext", "Ground-based RV jitter", V, 3),
        ("noise_phot", "Additional photometric white noise", "ppm", 0),
        ("noise_red", "Correlated photometric noise amplitude", "ppm", 0),
        ("noise_tau", "Photometric correlation time", "d", 3),
        ("noise_white", "AL white jitter per CCD measurement", U, 1),
        ("noise_transit", "AL jitter shared within each transit", U, 1),
        ("third_pct", "Third light relative to the binary flux", r"\%", 2),
    ],
}


def table(post):
    out = []
    labels = []
    for family, rows in GROUPS.items():
        out.append(r"\familyrow{" + family + "}")
        for key, name, units, digits in rows:
            vals = [
                f"{a:.{digits}f}".replace("-", r"\ensuremath{-}") for a in post[key]
            ]
            out.append(" & ".join([name, units, *vals]) + r" \\")
            labels.append(key)
    assert len(labels) == len(set(labels)) == 39
    return "\n".join(out)


def integer(v):
    return f"{v:,.0f}".replace(",", r"{,}")


def pm(x, y):
    return integer(x) + r"\pm" + integer(y)


def interval(q, digits=0):
    x, y, z = q
    return (
        f"{y:,.{digits}f}".replace(",", r"{,}")
        + "^{+"
        + f"{z-y:.{digits}f}"
        + "}_{-"
        + f"{y-x:.{digits}f}"
        + "}"
    )


def compose(root):
    with (root / "posterior.csv").open() as f:
        p = {
            r["name"]: [float(r[k]) for k in ("p16", "median", "p84")]
            for r in csv.DictReader(f)
        }
    d = read(root / "orbit.json")
    b = read(root / "beaming.json")
    assert (d["gaia"], d["tic"]) == (SID, TIC) and d["model"] == b["model"] == "common"
    assert d["clock"] == b["clock"] and b["sector_bootstraps"] == 20000
    np.testing.assert_allclose(
        d["clock"], [p[k][1] for k in ("period", "t_front", "t_back")]
    )
    z = d["positions"]
    assert z["within95"] == z["count"] == 8 and z["mean"][0] < 0 < z["mean"][1]
    primary, secondary = [d["signed"][name] for name in ("primary", "secondary")]
    assert (
        primary["positive"] == primary["n"] == 8
        and secondary["positive"] == secondary["n"] == 11
    )
    with (WORK / "closure/amplitudes.csv").open() as f:
        pulse = next(
            r
            for r in csv.DictReader(f)
            if (r["phot"], r["model"], r["estimator"]) == ("prf", "common", "signed")
        )
    np.testing.assert_allclose(
        [float(pulse[k]) for k in ("observed", "formal_error")],
        [primary["amp"], primary["se"]],
    )
    nuv = next(
        x
        for x in read(WORK / "closure/primary_flux.json")
        if x["model"] == "common" and x["T"] == 4400
    )
    tests = b["tests"]
    mask = tests["sap_masked"]
    assert (
        mask["positive"] == 4
        and mask["sign_null"]["total"] == 32
        and mask["mask_days"] == 1
    )
    fold = b["folds"]["sap_220"]
    diag = d["diagnostics"]
    assert (
        diag["saved_per_chain"] == 4000
        and diag["chains"] == 16
        and d["amplitude_draws"] == 64000
    )
    assert (d["Av"], d["gaussian_XP"]) == (0.09, 0.03)

    def amplitude(key):
        r = tests[key]
        assert r["coef"][0] > 0
        return pm(r["coef"][0], r["bootstrap_se"][0])

    terms = dict(
        G=f"{d['G']:.3f}",
        T=f"{d['T']:.3f}",
        DAYS=f"{p['period'][1]:.2f}",
        R=f"{p['rwd'][1]:.3f}",
        WEST=f"{-z['mean'][0]:.1f}",
        NORTH=f"{z['mean'][1]:.1f}",
        MAX=f"{z['maximum']:.1f}",
        STACK=f"{z['stack']:.1f}",
        PEAK=f"{p['peak'][1]:,.0f}",
        LO=f"{p['peak'][0]:,.0f}",
        HI=f"{p['peak'][2]:,.0f}",
        PULSE=pm(primary["amp"], primary["se"]),
        LOSS=pm(secondary["amp"], secondary["se"]),
        MATCH=f"{float(pulse['median']):,.0f}",
        FIGPEAK=f"{d['fig2_peak']:,.0f}",
        BEAM=interval(b["beam"], 1),
        ELLIP=interval(b["ellip"]),
        B1=f"{b['coefficients']['star']:.2f}",
        FOLD=pm(fold["coef"][0], fold["jackknife_se"][0]),
        ALL=amplitude("sap_all"),
        MASK=amplitude("sap_masked"),
        SIGN=str(mask["sign_null"]["upper"]),
        SAP=f"{tests['sap_all']['n']:,}",
        NMATCH=f"{tests['matched_sap']['n']:,}",
        NCUSTOM=f"{tests['custom_ap16']['n']:,}",
        M_SAP=amplitude("matched_sap"),
        M_AP=amplitude("matched_ap16"),
        ROWS=table(p),
        UL=f"{d['other']['geometry']['rwd']['p95']:.3f}",
        ALT=f"{d['other']['pipeline']['rwd']['p95']:.3f}",
        NUV=f"{nuv['remaining_nuv']['median']:.0f}",
        RHAT=f"{diag['max_rhat']:.4f}",
        BULK=f"{diag['min_bulk']:,.0f}",
        TAIL=f"{diag['min_tail']:,.0f}",
    )
    template = Path(__file__).with_name("brief.tex").read_text()
    mark = r"@([A-Z0-9_]+)@"
    assert set(re.findall(mark, template)) == set(terms)
    content = re.sub(mark, lambda m: terms[m[1]], template)
    assert not re.search(mark, content)
    return content


def render(root):
    root = root.resolve()
    name = "tic63082902_report"
    src = root / (name + ".tex")
    src.write_text(compose(root))
    with tempfile.TemporaryDirectory(prefix="tic63082902-plates-") as tmp:
        work = Path(tmp)
        cmd = [
            "pdflatex",
            "-no-shell-escape",
            "-interaction=nonstopmode",
            "-halt-on-error",
            "-output-directory=" + tmp,
            src.name,
        ]
        for _ in range(2):
            proc = subprocess.run(cmd, cwd=root, capture_output=True)
            if proc.returncode:
                raise RuntimeError(proc.stdout.decode(errors="replace")[-1600:])
        log = (work / (name + ".log")).read_text(errors="replace")
        for s in log.splitlines():
            if re.search("Overfull|Missing character|Warning", s):
                print(s)
        pdf = work / (name + ".pdf")
        info = subprocess.check_output(["pdfinfo", pdf], text=True)
        print(
            "\n".join(
                s
                for s in info.splitlines()
                if s.startswith(("Pages", "Title", "File size", "Page size"))
            )
        )
        assert not re.search(
            "Overfull|Missing character|undefined references|not found", log
        )
        assert re.search(r"Pages:\s*3\b", info)
        pages = subprocess.check_output(
            ["pdftotext", "-layout", pdf, "-"], text=True
        ).split("\f")
        for i, terms in enumerate(
            [
                ["FIGURE 1", "FIGURE 2", "Gaia DR4"],
                ["FIGURE 3", "APERTURE TEST", "220-bin fold"],
                ["TABLE 1", "Radius test", "White dwarf radius", "Metropolis"],
            ]
        ):
            for text in terms:
                assert text in pages[i], (i, text)
            assert SID in pages[i] and TIC in pages[i] and "52869343" not in pages[i]
        shutil.copyfile(pdf, root / pdf.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=WORK / "comparison")
    render(parser.parse_args().out)

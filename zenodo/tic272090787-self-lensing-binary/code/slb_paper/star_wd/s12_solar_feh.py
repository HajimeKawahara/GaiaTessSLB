"""s12_solar_feh.py -- mass of the primary from the same MIST fit as s04_mass_age.py, but at the metallicity that the
Gaia DR3 isochrone masses ('IsocLum', Gaia Collaboration, Arenou et al. 2023, Appendix E) assume: a Gaussian prior on
[M/H] centred on zero with a dispersion of 0.05.  Check: [Fe/H] = +0.20 +- 0.03 must reproduce the 0.987 Msun of s04.
The definitions of s04_mass_age.py are executed unchanged (everything before its 'out = {}' line).
Run: python -I s12_solar_feh.py -> data/solar_feh_mass.json
"""
import os, sys, json, io, contextlib
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "s04_mass_age.py")).read().split("\nout = {}\n")[0]
g = {"__file__": os.path.join(HERE, "s04_mass_age.py"), "__name__": "s04_defs"}
with contextlib.redirect_stdout(io.StringIO()):
    exec(compile(src, "s04_mass_age.py", "exec"), g)
post, TEFF, ETEFF, LUM, ELUM = g["posterior"], g["TEFF"], g["ETEFF"], g["LUM"], g["ELUM"]
out = {}
for name, f, ef in (("check_feh+0.20", 0.20, 0.03), ("solar_0.00+-0.05", 0.0, 0.05), ("solar_0.00+-0.03", 0.0, 0.03), ("adopted_prior_+0.30+-0.12", 0.30, 0.12)):
    r, _ = post(TEFF, ETEFF, LUM, ELUM, "L", feh=f, efeh=ef)
    out[name] = dict(M1_mean=r["M1"]["mean"], M1_sd=r["M1"]["sd"], M1_median=r["M1"]["median"], minus=r["M1"]["minus"], plus=r["M1"]["plus"], min_chi2=r["min_chi2"], R_mean=r["R"]["mean"])
    print("%-28s M1 = %.3f +- %.3f (median %.3f -%.3f +%.3f)  min chi2 %.2f  R %.3f" % (name, r["M1"]["mean"], r["M1"]["sd"], r["M1"]["median"], r["M1"]["minus"], r["M1"]["plus"], r["min_chi2"], r["R"]["mean"]))
json.dump(out, open(os.path.join(HERE, "data", "solar_feh_mass.json"), "w"), indent=1)

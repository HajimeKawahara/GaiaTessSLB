"""From the GaiaTessSLB root, inspect saved draws on the CPU. No sampling or new data."""

import argparse
import json
from pathlib import Path
from hashlib import sha256
import jax
import jax.numpy as jnp
import numpy as np
from joint_slb import jax_fit
from slb5_epochs import data as data5, model as model5, likelihood as likelihood5
from slc6 import secondary as model6, model as orbit6
from slc6.parallel_ou import parallel_ou
from .cases import CASES, implementation_hashes, sampler_hashes

assert jax.config.x64_enabled
jax_fit.ou_whiten = parallel_ou


def examine(case):
    name, folder = case.name, case.folder
    source_pins = implementation_hashes(case)
    record = Path(case.record)
    pins = json.loads(record.read_text())[case.group]
    for filename in (
        "preflight.json",
        "fit_definition.json",
        "analysis.json",
        "nuts_gpu_samples.npz",
    ):
        item = folder / filename
        assert sha256(item.read_bytes()).hexdigest() == pins[str(item)], item
    preflight = json.loads((folder / "preflight.json").read_text())
    assert preflight["all_passed"] and all(preflight["checks"].values())
    spec = json.loads((folder / "fit_definition.json").read_text())
    assert sha256(Path(case.manifest).read_bytes()).hexdigest() == spec["input_manifest_sha256"]
    config = spec["configuration"]
    assert spec["atmosphere"] == "DA" and (config["oversample"], config["order"]) == (15, 40)
    analysis = json.loads((folder / "analysis.json").read_text())
    sample_path = folder / "nuts_gpu_samples.npz"
    digest = pins[str(sample_path)]
    assert digest == analysis["samples_sha256"]
    if name == "SLB5":
        data, model, orbit = data5.load_data(full=True, write=False), model5, model5
        cls = likelihood5.Likelihood
    else:
        data, model, orbit = model6.load_data(), model6, orbit6
        cls = model6.Likelihood
    like = cls(data, spec["atmosphere"], config["oversample"], config["order"])

    observed = (
        len(data["phot"]),
        len(like.rv["time"]),
        like.ast_n,
        len(like.transform.keys),
    )
    if observed != (sum(case.windows), case.rv, case.al, case.parameters):
        raise ValueError(f"Unexpected data selection in {case.name}: {observed}")

    if set(like.transform.keys) != set(spec["specifications"]):
        raise ValueError(f"Different parameter fields in {case.name}")

    @jax.jit
    def evaluate(z):
        p, jac = like.transform.physical(z)
        d = model.derived(p)
        c = like.components(p)
        # Surface fluxes and positions are from the implementation.
        # Check only the interface to the light-weighted along-scan projection.
        theta, t = like.theta, like.ast_time
        reflected = {**p, "cosi": -p["cosi"]}
        r1, r2 = orbit.positions(t, p, d)
        neg1, neg2 = orbit.positions(t, reflected, d)

        def proj(r):
            return r[:, 0] * jnp.cos(theta) + r[:, 1] * jnp.sin(theta)

        return dict(
            phot=c["phot"],
            rv=c["rv"],
            al_branches=like.astrometry_loglikes(p),
            al=c["astrometry"],
            prior=like.log_prior(p),
            jac=jac,
            U=like.potential(z),
            parallax=p["parallax"],
            f_g=d["f_g"],
            f_tess=d["f_tess"],
            beta_g=d["beta_g"],
            third=p["third_light"],
            depth=d["secondary_depth_ppm"],
            m1=p["m1"],
            m2=p["m2"],
            period=p["period"],
            a_au=d["a_au"],
            B=d["B"],
            r1=p["r1"],
            r2=d["rwd_solar"],
            wd_G=model5.surface_flux(p["t2"], d["logg_wd"], "G"),
            wd_T=model5.surface_flux(p["t2"], d["logg_wd"], "TESS"),
            star_G=model5.core.surface_photon_flux(p["t1"], "G"),
            star_T=model5.core.surface_photon_flux(p["t1"], "TESS"),
            proj1_neg=proj(neg1),
            proj2_neg=proj(neg2),
            al_orbit_neg=model.photocentre_al(t, theta, reflected),
            proj1=proj(r1),
            proj2=proj(r2),
            al_orbit=model.photocentre_al(t, theta, p),
        )

    rows = []
    with np.load(sample_path, allow_pickle=False) as s:
        shapes = s["unconstrained"].shape
        for chain in range(shapes[0]):
            value = evaluate(s["unconstrained"][chain, -1])
            row = {k: np.asarray(v).tolist() for k, v in value.items()}
            row.update(
                chain=chain,
                draw=shapes[1] - 1,
                saved_U=float(s["diagnostic_potential_energy"][chain, -1]),
            )
            rows.append(row)
            print(name, chain, "U - saved", row["U"] - row["saved_U"], flush=True)
    return dict(
        case=config["case"],
        implementation=source_pins,
        file=str(sample_path),
        sha256=digest,
        evidence=str(record),
        saved_preflight_checks=len(preflight["checks"]),
        sample_shape=shapes,
        n_al=like.ast_n,
        n_rv=len(like.rv["time"]),
        n_windows=len(like.data["phot"]),
        rows=rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New path outside the record directory")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Use Python without -O to retain input integrity checks")
    result = {
        "sampler": sampler_hashes(),
        "jax": jax.__version__,
        "platform": jax.default_backend(),
        "x64": jax.config.x64_enabled,
        "GM": float(model5.GM),
    }
    for case in CASES:
        result[case.name] = examine(case)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, allow_nan=False)

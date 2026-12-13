"""Build review candidates in a new directory, leaving the adopted files untouched."""

import argparse
import json
from pathlib import Path

import yaml
from mceg.adoption import Adoption
from mceg.schema_v03 import equation_digest, binding_digest
from mceg.schema_v04 import decision_basis_digest
from mceg.schema_v05 import mathematical_model_digest
from mceg.schema_v06 import ContractV06

from .cases import CASES, GRID, digest, implementation_hashes, sampler_hashes
from .definitions import QUANTITIES, ROLES, definitions, ref
from .verification import connections, verify

CONTRACT = "mceg/contracts/epoch_wd.yaml"
RECEIPTS = "mceg/evidence/20261213/epoch_wd"
PROVIDER = dict(
    repository="https://github.com/HajimeKawahara/GaiaTessSLB",
    revision="b432dfa6f7a4ecbd6b7b8de252204af3f420ea5b",
)


def implementation(case):
    slb5 = case.name == "SLB5"
    physics = "slb5_epochs/model.py" if slb5 else "slc6/secondary.py"
    likelihood = "slb5_epochs/likelihood.py" if slb5 else "slc6/secondary.py"
    base = likelihood if slb5 else "slc6/likelihood.py"
    bindings = []

    def link(eq, path, symbol, arguments, result, note):
        bindings.append(
            dict(
                id=case.model + "_" + eq,
                subject=case.model,
                equation=ref(eq),
                source=path,
                symbol=symbol,
                arguments={arg: dict(symbol=name) for arg, name in arguments.items()},
                result=result,
                note=note,
            )
        )

    if slb5:
        link(
            "radius5",
            "joint_slb/jax_model.py",
            "radius_solar",
            dict(mass_msun="m2", teff_K="t2"),
            "r2",
            "Inspect the scalar declaration under the JAX vectorization decorator.",
        )
    else:
        link(
            "radius6",
            "slc6/model.py",
            "radius_solar",
            dict(mass="m2", temp="t2"),
            "r2",
            "Use the extended radius table for SLB6.",
        )
    link(
        "spectra",
        "slb5_epochs/model.py",
        "surface_flux",
        dict(temp="t2", logg="logg"),
        None,
        "Called for both DA bands. The primary uses joint_slb.jax_model.surface_photon_flux.",
    )
    link(
        "photometry",
        physics,
        "light_curve",
        dict(time="time", exposure="exposure"),
        "curve",
        "p supplies orbit and stellar parameters. Use the default summed mode with DA.",
    )
    link(
        "photocentre",
        physics,
        "photocentre_al",
        {},
        "al_orbit",
        "Calculate G light weights and apparent positions internally from p, time and theta.",
    )
    link(
        "velocity",
        "slb5_epochs/model.py" if slb5 else "slc6/model.py",
        "radial_velocity",
        dict(time="time"),
        "rv_mean",
        "Orbital velocity and gamma are computed from p.",
    )
    link(
        "windows",
        likelihood,
        "Likelihood.phot_loglikes",
        dict(p="p"),
        None,
        "Per-event values are summed in components. OU whitening uses parallel_ou.",
    )
    link(
        "epochs",
        likelihood,
        "Likelihood.astrometry_loglikes",
        dict(p="p"),
        None,
        "Return the pair lp, lm in that order using the data of the instance.",
    )
    link(
        "inclination",
        likelihood,
        "Likelihood.components",
        {},
        None,
        "The astrometry field applies logsumexp to both AL terms with equal weights.",
    )
    link(
        "prior5" if slb5 else "prior6",
        base,
        "Likelihood.log_prior",
        dict(p="p"),
        "prior",
        "Includes the log-amplitude coordinate factors.",
    )
    link(
        "transform",
        base,
        "Transform.physical" if slb5 else "to_physical",
        dict(z="z"),
        None,
        "Return the bounded parameter dictionary and log Jacobian.",
    )
    link(
        "potential",
        base,
        "Likelihood.potential",
        {},
        "U",
        "Takes z and computes logpost and jac internally. SLB6 inherits the base method with overridden components.",
    )
    entry_points = [b["source"] + ":" + b["symbol"] for b in bindings]
    subject = dict(
        id=case.model,
        implementation=dict(**PROVIDER, entry_points=entry_points),
        selected_files=implementation_hashes(case),
    )
    return subject, bindings


def inputs(case):
    manifest = json.loads(Path(case.manifest).read_text())
    spec = json.loads((case.folder / "fit_definition.json").read_text())
    config = spec["configuration"]
    pins = json.loads(Path(case.record).read_text())[case.group]
    artifacts = dict(manifest["files"])
    artifacts[case.manifest] = spec["input_manifest_sha256"]
    artifacts[case.record] = digest(case.record)
    if case.name == "SLB5":
        artifacts[GRID] = pins[GRID]
    for name in ("fit_definition.json", "preflight.json", "analysis.json", "nuts_gpu_samples.npz"):
        path = str(case.folder / name)
        artifacts[path] = pins[path]
    for path, expected in artifacts.items():
        if digest(path) != expected:
            raise ValueError(f"Archived hash mismatch for {path}")
    if (
        spec["atmosphere"] != "DA"
        or (config["oversample"], config["order"]) != (15, 40)
        or len(spec["specifications"]) != case.parameters
        or (manifest["rv_points"], manifest["astrometry_ccds"]) != (case.rv, case.al)
        or tuple(sum(e["kind"] == k for e in manifest["events"]) for k in ("primary", "secondary"))
        != case.windows
    ):
        raise ValueError(f"Unexpected fit configuration for {case.name}")
    star = manifest["star"]
    scope = f"{case.name} (TIC {case.tic}), {config['case']} in {case.run}"
    settings = dict(
        case=config["case"],
        tic=case.tic,
        atmosphere="DA",
        primary_windows=case.windows[0],
        secondary_windows=case.windows[1],
        phot_points=manifest["phot_points"],
        rv_points=case.rv,
        al_ccds=case.al,
        al_transits=manifest["astrometry_transits"],
        tref_btjd=manifest.get("reference_btjd", manifest.get("model_reference_btjd")),
        coordinates=case.parameters,
        fields=", ".join(sorted(spec["specifications"])),
        prior=spec["prior_note"],
        primary_msun=star["mass"],
        primary_rsun=star["radius"],
        primary_teff_K=star["teff"],
        oversample=config["oversample"],
        order=config["order"],
    )
    return dict(id=case.model, scope=scope, settings=settings), artifacts, config


def records():
    evidence_ids = [case.model + "_draws" for case in CASES]
    data = dict(
        schema_version="0.6",
        model=dict(
            id="epoch_wd",
            name="SLB5 and SLB6 epoch DA fits",
            description="Adopted TESS, RV and epoch astrometry models for the December analysis.",
            implementation=dict(**PROVIDER, entry_points=[]),
        ),
        assumptions=[
            dict(
                statement="DA secondary and blackbody primary. SED and evolution comparisons are external to the likelihood.",
                evidence=evidence_ids,
            )
        ],
        limitations=[
            dict(
                statement="Algebra and sparse saved draws cannot validate the stellar models, likelihood assumptions or convergence.",
                evidence=evidence_ids,
            )
        ],
        domains=[
            dict(
                kind="scientific_applicability",
                status="unknown",
                description="Conditional interpretation of these two fits only.",
                conditions=[],
                evidence=evidence_ids,
            )
        ],
        quantities=[
            dict(
                **ref(k),
                **v,
                domain="Within the declared fit bounds and valid interpolation support.",
            )
            for k, v in QUANTITIES.items()
        ],
        mathematical_models=[],
        bindings=[],
        subjects=[],
        contexts=[],
        claims=[],
        evidence=[],
        assessments=[],
    )
    equations, configs = {}, {}
    for case, ev in zip(CASES, evidence_ids, strict=True):
        context, artifacts, configs[case.name] = inputs(case)
        subject, bindings = implementation(case)
        eqs, relations = definitions(case)
        for eq in eqs:
            if equations.setdefault(eq["id"], eq) != eq:
                raise ValueError(f"Different definitions for {eq['id']}")
        scope = context["scope"]
        data["model"]["implementation"]["entry_points"].extend(
            subject["implementation"]["entry_points"]
        )
        data["subjects"].append(subject)
        data["bindings"].extend(bindings)
        data["contexts"].append(context)
        data["mathematical_models"].append(
            dict(
                **ref(case.model),
                scope=scope,
                description=context["settings"]["prior"],
                quantities={k: dict(quantity=ref(k), role=role) for k, role in ROLES.items()},
                relations=relations,
            )
        )
        for kind, statement in [
            (
                "numerical_verification",
                "The selected composed interfaces agree with the CPU evaluation on the last draw of each chain. Its potential also reproduces the saved value within 1e-8.",
            ),
            ("physical_validation", "The adopted assumptions adequately describe the real system."),
        ]:
            data["claims"].append(
                dict(
                    **ref(case.model + "_" + kind),
                    kind=kind,
                    statement=statement,
                    scope=scope,
                    mathematical_models=[ref(case.model)],
                    equations=[b["equation"] for b in bindings]
                    if kind == "numerical_verification"
                    else [],
                )
            )
        path = f"{RECEIPTS}/{case.model}.json"
        data["evidence"].append(
            dict(
                id=ev,
                kind="numerical_test",
                result="passed",
                scope=scope,
                summary="Numerical comparison of the primary axis, band ratios, photocentre, full eclipse, inclination average and potential at four saved draws.",
                subject=case.model,
                context=case.model,
                sources=[path, case.record, case.manifest],
                artifacts=[dict(source=p, sha256=h) for p, h in sorted(artifacts.items())],
                reviews=[
                    dict(
                        actor="software",
                        actor_name="scripts.model_records.verification",
                        human_verification="none",
                        scope="Selected interfaces at four saved draws",
                        method="Check absolute residuals and the wrong-band control against recorded tolerances.",
                        outcome="All specified checks passed.",
                        source=path,
                    )
                ],
                provenance=dict(
                    role="primary",
                    location=path,
                    inspection="inspected",
                    note="CPU x64 replay of archived chains and a TESS-for-G negative control.",
                ),
            )
        )
    data["equations"] = list(equations.values())
    data["model"]["implementation"]["entry_points"] = sorted(
        set(data["model"]["implementation"]["entry_points"])
    )
    return data, configs


def reviews(contract, case, model_pin):
    bindings = [b for b in contract.bindings if b.subject == case.model]
    selected = {b.equation.id for b in bindings}
    eq_pins = [
        dict(**ref(e.id), sha256=equation_digest(e)) for e in contract.equations if e.id in selected
    ]
    code_pins = [dict(id=b.id, sha256=binding_digest(b)) for b in bindings]
    common = dict(
        kind="evidence_support",
        claim_revision="1",
        subject=case.model,
        context=case.model,
        evidence=[case.model + "_draws"],
        origin="reviewed",
        mathematical_model_pins=[model_pin],
    )
    return [
        dict(
            **common,
            id=case.model + "_interfaces",
            claim=case.model + "_numerical_verification",
            method=dict(
                **ref("cpu_draws"),
                description="Review the scoped CPU residuals and the archived input and output hashes.",
            ),
            equation_pins=eq_pins,
            binding_pins=code_pins,
            status="supported",
            reasons=[
                "All named errors satisfy the individual tolerances. The wrong-band control exceeds the AL tolerance."
            ],
        ),
        dict(
            **common,
            id=case.model + "_adequacy",
            claim=case.model + "_physical_validation",
            method=dict(
                **ref("scope_review"),
                description="Check whether the replay independently tests astrophysical adequacy.",
            ),
            status="unknown",
            reasons=["These evaluations share the provider's physics, data and likelihood code."],
        ),
    ]


class PlainYaml(yaml.SafeDumper):
    def ignore_aliases(self, data):
        return True


def write_yaml(output, path, data):
    target = output / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        yaml.dump(data, Dumper=PlainYaml, sort_keys=False, width=115), encoding="utf-8"
    )


def generate(draws, output):
    data, configs = records()
    contract = ContractV06.model_validate(data)
    receipts = {}
    for case, model, ev in zip(CASES, contract.mathematical_models, data["evidence"], strict=True):
        provider = draws[case.name]["implementation"]
        if draws["sampler"] != sampler_hashes() or provider != implementation_hashes(case):
            raise ValueError("Provider or sampler changed since the saved-draw replay")
        receipt = verify(contract, model, case, draws, configs[case.name])
        pin = dict(
            **ref(model.id), sha256=mathematical_model_digest(contract, model.id, model.revision)
        )
        receipt["model_pin"] = pin
        receipt["source_sha256"] = {
            **sampler_hashes(),
            **{
                str(p): digest(p)
                for p in (
                    Path("scripts/model_records") / name
                    for name in ("definitions.py", "verification.py", "generate.py")
                )
            },
        }
        path = ev["sources"][0]
        receipts[path] = receipt
        data["assessments"].extend(reviews(contract, case, pin))
    data["follow_ups"] = [
        dict(
            id=case.model + "_external_test",
            target_kind="assessment",
            target=case.model + "_adequacy",
            action=f"Confront {case.name} predictions with independent observations and assess sensitivity to the adopted atmosphere and cooling tracks.",
            completion="A separate physical assessment documents the independent data, comparison and applicability limits.",
        )
        for case in CASES
    ]
    output.mkdir(parents=True, exist_ok=False)
    for ev in data["evidence"]:
        path = ev["sources"][0]
        target = output / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(receipts[path], indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        ev["artifacts"].append(dict(source=path, sha256=digest(target)))
        ev["artifacts"].extend(
            dict(source=p, sha256=h) for p, h in receipts[path]["source_sha256"].items()
        )
    contract = ContractV06.model_validate(data)
    write_yaml(output, CONTRACT, data)
    for case in CASES:
        review = case.model + "_interfaces"
        selection = Adoption.model_validate(
            dict(
                format="mceg-adoption-v1",
                id=case.model,
                scope=f"{case.name} adopted DA epoch fit in {case.run}",
                contract=CONTRACT,
                model=ref(case.model),
                assessment=dict(
                    id=review, sha256=decision_basis_digest(contract, "assessment", review)
                ),
                connections=connections(),
            )
        )
        write_yaml(output, f"mceg/adoptions/{case.model}.yaml", selection.model_dump())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draws", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="New staging directory")
    args = parser.parse_args()
    generate(json.loads(args.draws.read_text()), args.output)

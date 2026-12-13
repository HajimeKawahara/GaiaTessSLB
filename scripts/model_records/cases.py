"""The two fits selected in the December manuscript, with independent data and priors."""

from dataclasses import dataclass
from pathlib import Path
from hashlib import sha256


@dataclass(frozen=True)
class Case:
    name: str
    tic: str
    run: str
    manifest: str
    record: str
    group: str
    windows: tuple[int, int]
    rv: int
    al: int
    parameters: int

    @property
    def model(self):
        return self.name.lower() + "_epoch_da"

    @property
    def folder(self):
        return Path(self.run)


GRID = "results/full_sample/candidate_272090787/epoch_refit_20261208/atmosphere_band_grid.npz"
CASES = (
    Case(
        "SLB5",
        "272090787",
        "results/full_sample/candidate_272090787/epoch_refit_20261208/full_DA",
        "results/full_sample/candidate_272090787/epoch_refit_20261208/full_input_manifest.json",
        "mceg/evidence/20261208/tic272090787/epoch_refit.json",
        "products",
        (11, 6),
        40,
        660,
        26,
    ),
    Case(
        "SLB6",
        "382044802",
        "results/runs/slb6_secondary_DA_v4_20261208",
        "results/runs/slb6_secondary_DA_v4_20261208/input_manifest.json",
        "mceg/evidence/20261208/tic382044802/secondary_fit.json",
        "products_sha256",
        (40, 36),
        31,
        681,
        22,
    ),
)


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def implementation_hashes(case):
    """Pin the JAX provider used for the replay, separately from the historical fit."""
    sources = [
        "joint_slb/model.py",
        "joint_slb/jax_fit.py",
        "joint_slb/jax_model.py",
        "joint_slb/wd.py",
        "joint_slb/data.py",
        "joint_slb/fit.py",
        "slc6/likelihood.py",
        "slc6/data.py",
        "slc6/model.py",
        "slc6/parallel_ou.py",
        "slb5_epochs/model.py",
        "slb5_epochs/data.py",
    ] + (
        ["slb5_epochs/likelihood.py", "slb5_epochs/run.py"]
        if case.name == "SLB5"
        else ["slc6/secondary.py", "slc6/kepler.py", "scripts/fitting/run_slb6_secondary.py"]
    )
    return {path: digest(path) for path in sorted(sources)}


def sampler_hashes():
    return {
        str(p): digest(p)
        for p in [
            Path("scripts/model_records") / name
            for name in ("cases.py", "sample.py", "__init__.py")
        ]
    }

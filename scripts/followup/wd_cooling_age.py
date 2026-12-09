"""Map the adopted SLB5/6 WD mass-temperature posteriors to cooling ages."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUNS = {
    "SLB5": "results/full_sample/candidate_272090787/epoch_refit_20261208/full_DA",
    "SLB6": "results/runs/slb6_secondary_DA_v4_20261208",
}
POSTERIOR_HASHES = {
    "SLB5": "dd6b3237de6c8db0d029c7b9ed4ca83955bb472e79f9e5243d86a52fe221d230",
    "SLB6": "139fa3ed2f4da98057884febcb5cfcd803349e14cf3d1e4a5ee47c0c0b3571ee",
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def quantiles(value):
    return dict(zip(["p16", "median", "p84"], np.quantile(value, [.16, .5, .84]).tolist()))


class CoolingGrid:
    def __init__(self):
        self.tracks, self.inputs = [], {}
        for folder in ["data/raw/wd_model", "data/raw/slc6_wd_extension"]:
            directory = ROOT / folder
            manifest = json.loads((directory / "provenance.json").read_text())
            for record in manifest["files"]:
                name = record.get("file", Path(record.get("path", "")).name)
                if not name.startswith("seq_") or not name.endswith("_thick.txt"):
                    continue
                path = directory / name
                assert sha(path) == record["sha256"], path
                rows = np.array([[float(x) for x in line.split()]
                                 for line in path.read_text().splitlines()[5::3]])
                assert rows.shape[1] == 6 and np.all(np.diff(rows[:, 1]) < 0)
                assert rows[0, 4] == 0 and np.all(np.diff(rows[:, 4]) > 0)
                # Age is in years, as in the published Montreal mass tables.
                # Exclude the zero-age initial model before taking logarithms.
                rows = rows[rows[:, 4] > 0][::-1]
                self.tracks.append((int(name.split("_")[1])/100, rows[:, 1], rows[:, 4]))
                self.inputs[str(path.relative_to(ROOT))] = record["sha256"]
        self.tracks.sort(key=lambda row: row[0])
        self.masses = np.array([row[0] for row in self.tracks])
        np.testing.assert_allclose(self.masses, np.linspace(.4, 1.3, 19), atol=1e-12)

    def age(self, mass, temperature, logarithmic=True):
        mass, temperature = np.broadcast_arrays(np.asarray(mass, float), np.asarray(temperature, float))
        if (np.any(~np.isfinite(mass)) or np.any(~np.isfinite(temperature))
                or np.any((mass < .4) | (mass > 1.3))
                or np.any((temperature < 3000) | (temperature > 40000))):
            raise ValueError("Cooling interpolation requires 0.4--1.3 Msun and 3000--40000 K.")
        m, t = mass.ravel(), temperature.ravel()
        hi = np.clip(np.searchsorted(self.masses, m, side="right"), 1, len(self.masses)-1)
        lo = hi-1
        values = []
        for _, track_t, track_age in self.tracks:
            assert track_t[0] <= 3000 and track_t[-1] >= 40000
            ordinate = np.log(track_age) if logarithmic else track_age
            values.append(np.interp(np.log(t), np.log(track_t), ordinate))
        values = np.asarray(values)
        j = np.arange(m.size)
        weight = (m-self.masses[lo])/(self.masses[hi]-self.masses[lo])
        result = (1-weight)*values[lo, j] + weight*values[hi, j]
        return (np.exp(result) if logarithmic else result).reshape(mass.shape)

    def validate(self):
        node_errors = []
        for mass, temp, age in self.tracks:
            use = (temp >= 3000) & (temp <= 40000)
            node_errors.extend(abs(self.age(mass, temp[use])/age[use]-1))
        assert max(node_errors) < 1e-12
        for mass, temp in [(.39, 10000), (1.31, 10000), (.65, 2999), (.65, 40001)]:
            try:
                self.age(mass, temp)
            except ValueError:
                continue
            raise AssertionError("Out-of-grid point accepted")
        # Independent published pure-H Table_Mass_0.65 entry at 10,000 K.
        anchor = float(self.age(.65, 10000))
        assert abs(anchor/7.069e8-1) < 1e-4
        return dict(native_node_max_relative_error=float(max(node_errors)),
                    extrapolation_rejected=True,age_unit="yr",
                    reference_age_yr=7.069e8,interpolated_reference_age_yr=anchor,
                    reference_url="https://www.astro.umontreal.ca/~bergeron/CoolingModels/Tables/Table_Mass_0.65")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, required=True)
    args = parser.parse_args()
    grid = CoolingGrid()
    validation = grid.validate()
    results, arrays, inputs = {}, {}, dict(grid.inputs)
    temperature = np.geomspace(40000, 5000, 501)
    curves = [temperature]
    for label, run in RUNS.items():
        path = ROOT / run / "nuts_gpu_samples.npz"
        assert sha(path) == POSTERIOR_HASHES[label]
        analysis = json.loads((ROOT / run / "analysis.json").read_text())
        assert analysis["samples_sha256"] == POSTERIOR_HASHES[label]
        inputs[str(path.relative_to(ROOT))] = POSTERIOR_HASHES[label]
        with np.load(path) as src:
            mass, temp = src["m2"].ravel(), src["t2"].ravel()
        age = grid.age(mass, temp)
        linear_age = grid.age(mass, temp, logarithmic=False)
        sensitivity = np.max(abs(np.quantile(linear_age, [.16, .5, .84])
                                 / np.quantile(age, [.16, .5, .84])-1))
        assert sensitivity < .01
        results[label] = dict(draws=len(age),mass_msun=quantiles(mass),temperature_K=quantiles(temp),
                             cooling_age_yr=quantiles(age),cooling_age_Gyr=quantiles(age/1e9),
                             mass_temperature_correlation=float(np.corrcoef(mass, temp)[0, 1]),
                             linear_age_interpolation_max_quantile_change=float(sensitivity))
        for key, value in [("mass_msun", mass), ("temperature_K", temp), ("age_yr", age)]:
            arrays[label+"_"+key] = value
        track = grid.age(np.median(mass), temperature)
        assert np.all(np.diff(track) > 0)
        curves.append(track)
    args.outdir.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.outdir / "cooling_age_samples.npz", **arrays)
    np.savetxt(args.outdir / "cooling_curves.csv", np.column_stack(curves), delimiter=",",
               header="temperature_K,SLB5_age_yr,SLB6_age_yr", comments="")
    summary = dict(
        targets=results,
        model=dict(reference="Bedard et al. (2020), ApJ 901, 93",doi="10.3847/1538-4357/abafbe",
                   url="https://www.astro.umontreal.ca/~bergeron/CoolingModels/",
                   core="Homogeneous equal-mass carbon/oxygen",q_H=1e-4,q_He=1e-2,
                   interpolation="Linear log(age) versus log(Teff) on native tracks, then linear log(age) in WD mass; no extrapolation.",
                   age_definition="Time since the initial hot WD model, excluding the progenitor lifetime.",
                   uncertainties="Joint mass-temperature draws preserve their correlation. Intervals are conditional on the adopted CO-core thick-H cooling and DA atmosphere models; cooling-model systematics and binary thermal history are not propagated."),
        validation=dict(passed=True,**validation,all_posterior_draws_in_domain=True,
                        correlated_mass_temperature_samples=True,monotonic_display_curves=True),
        source_sha256=sha(Path(__file__)),inputs_sha256=inputs,
        products_sha256={p.name:sha(p) for p in sorted(args.outdir.iterdir())})
    (args.outdir / "cooling_age_summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(json.dumps(dict(targets=results,validation=summary["validation"]), indent=2))


if __name__ == "__main__":
    main()

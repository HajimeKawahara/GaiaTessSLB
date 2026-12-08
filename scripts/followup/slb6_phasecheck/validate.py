"""Run numerical tests and validate a saved SLB6 phase-check product bundle."""
import argparse
import hashlib
import json
from pathlib import Path
import unittest
import numpy as np
from . import test_phasecheck
from .core import combine_statistics
from .inputs import InputBundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--products", type=Path, required=True)
    parser.add_argument("--input-manifest", type=Path)
    args = parser.parse_args()
    product = args.products.resolve()
    summary = json.loads((product / "summary.json").read_text())
    test_phasecheck.PhaseCheckTests.input_manifest = args.input_manifest
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(test_phasecheck))
    checks = {"numerical_tests":result.wasSuccessful()}
    inputs = InputBundle(manifest=args.input_manifest)
    inputs.verify()
    checks["pinned_inputs_verified"] = True
    checks["input_manifest_matches"] = inputs.fingerprint() == summary["input_manifest_sha256"]
    here = Path(__file__).resolve().parent
    checks["source_hashes_match"] = all(hashlib.sha256((here/name).read_bytes()).hexdigest() == expected
                                         for name, expected in summary["code_sha256"].items())
    checks["zero_fiducial_overlap"] = summary["photometry"]["fiducial_native_overlap"] == 0
    checks["count_level_injections"] = all(r["max_absolute_coefficient_error_ppm"] < .5 for r in summary["count_level_injection_checks"])
    with np.load(product / "diagnostic_sufficient_statistics.npz") as saved:
        for config, expected in summary["diagnostics"].items():
            normal, rhs = saved[config+"_normal"], saved[config+"_rhs"]
            recovered = combine_statistics([dict(normal=a, rhs=b) for a,b in zip(normal, rhs)])
            checks[config+"_statistics_reproduced"] = bool(
                np.allclose(recovered["coefficients_ppm"], expected["coefficients_ppm"], rtol=1e-12, atol=1e-10)
                and np.allclose(recovered["sector_bootstrap_std_ppm"], expected["sector_bootstrap_std_ppm"], rtol=1e-12))
    required = ["fixed_prediction_overlay.png", "fixed_prediction_overlay.pdf", "season_checks.png",
                "season_checks.pdf", "diagnostic_amplitudes.png", "mask_audit.csv"]
    checks["expected_products_present"] = all((product/name).stat().st_size > 0 for name in required)
    receipt = dict(passed=all(checks.values()), numerical_tests_run=result.testsRun,
                   numerical_test_failures=len(result.failures), numerical_test_errors=len(result.errors),
                   checks=checks,
                   scope="Numerics, data exclusion, frozen-input/source integrity, linear correction and count-level injections. No calibrated astrophysical significance or model-adequacy assessment.",
                   products_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(product.iterdir())
                                    if p.is_file() and p.name != "validation.json"})
    (product / "validation.json").write_text(json.dumps(receipt, indent=2)+"\n")
    print(json.dumps(receipt, indent=2))
    if not receipt["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

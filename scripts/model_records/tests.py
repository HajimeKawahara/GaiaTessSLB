"""Run with the MCEG environment, without importing the numerical provider."""

import json
from pathlib import Path
import subprocess
import unittest

import sympy as sp
from mceg.adoption import Adoption, check_adoption
from mceg.connections import check_connection
from mceg.coverage import Inventory
from mceg.tracking import Tracking
from mceg.schema_v05 import mathematical_model_digest
from mceg.schema_v06 import ContractV06
from mceg.validator import load_contract, read_document

from .cases import CASES, digest
from .definitions import equality
from .generate import CONTRACT, RECEIPTS
from .verification import connections, LIMITS


class AdoptedModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.contract = load_contract(CONTRACT)
        cls.inventory = Inventory.model_validate(read_document("mceg/models.yaml"))
        cls.tracking = Tracking.model_validate(read_document("mceg/tracking.yaml"))

    def test_inventory_scope(self):
        # A narrower scan could otherwise hide an entire model family.
        roots = {"joint_slb", "slb5_epochs", "slc6", "scripts/fitting", "scripts/figures"}
        self.assertLessEqual(roots, set(self.inventory.source_roots))
        self.assertIn("mceg/adoptions", self.tracking.adoption_roots)
        contracts = {
            str(p)
            for p in Path("mceg/contracts").rglob("*")
            if p.suffix.lower() in {".yaml", ".yml", ".json"}
        }
        # Keep both candidate inventories separate from the two manuscript fits.
        other = {"mceg/contracts/tic382044802_followup.yaml"}
        for date, tic in (("20261219", "52869343"), ("20261220", "63082902")):
            candidate = Inventory.model_validate(
                read_document(f"mceg/evidence/{date}/tic{tic}/models.yaml")
            )
            self.assertEqual(set(candidate.contract_roots), {f"mceg/contracts/tic{tic}_followup.yaml"})
            other.update(candidate.contract_roots)
        # The OpenOrbit survey has a separate source inventory and no joint adoption.
        base = Path("mceg/evidence/20261223/selection6")
        survey = Inventory.model_validate(read_document(base / "models.yaml"))
        status = Tracking.model_validate(read_document(base / "tracking.yaml"))
        self.assertEqual(set(survey.contract_roots), {"mceg/contracts/selection6.yaml"})
        self.assertIn("scripts/search/selection6", survey.source_roots)
        self.assertEqual(set(status.models), {"selection6_openorbit"})
        self.assertEqual(status.models["selection6_openorbit"].state, "incomplete")
        self.assertNotIn("selection6_openorbit", self.tracking.models)
        other.update(survey.contract_roots)
        self.assertEqual(contracts - set(self.inventory.contract_roots), other)
        self.assertEqual(contracts - other, set(self.inventory.contract_roots))

    def test_every_retained_fit_is_accounted_for(self):
        # Local scratch fits under ignored results/ are free to evolve.
        tracked = (
            subprocess.check_output(["git", "ls-files", "-z", "--", "results/*fit_definition.json"])
            .decode()
            .split("\0")
        )
        retained = {p for p in tracked if Path(p).name == "fit_definition.json"}
        archived = {p for p in self.inventory.files if Path(p).name == "fit_definition.json"}
        current = {str(case.folder / "fit_definition.json") for case in CASES}
        self.assertFalse(archived & current)
        self.assertEqual(
            retained, archived | current, "Classify each new fit as adopted or historical"
        )

    def test_tracking_matches_figure_and_table(self):
        active = {k for k, v in self.tracking.models.items() if v.state == "current"}
        self.assertEqual(active, {c.model for c in CASES})
        table = read_document("paper_materials/tables/joint_system_parameters.json")["input_sha256"]
        base = Path("results/figure2_pointwise_medians_20261209")
        for case in CASES:
            with self.subTest(system=case.name):
                row = self.tracking.models[case.model]
                outputs = {
                    str(case.folder / name)
                    for name in ("fit_definition.json", "analysis.json", "nuts_gpu_samples.npz")
                }
                self.assertEqual(set(row.outputs), outputs)
                self.assertEqual(row.adoption, f"mceg/adoptions/{case.model}.yaml")
                self.assertEqual(set(row.required_connections), {c.id for c in connections()})
                for section in ("physics", "observation", "likelihood", "prior", "transform"):
                    self.assertTrue(row.sections[section].relations, section)
                (figure_path,) = (base / case.name.lower()).glob(f"tic{case.tic}_*.json")
                figure = read_document(figure_path)
                self.assertEqual(figure["run"], case.run)
                samples = str(case.folder / "nuts_gpu_samples.npz")
                self.assertEqual(figure["samples_sha256"], table[samples])
                for name in ("analysis.json", "nuts_gpu_samples.npz"):
                    path = str(case.folder / name)
                    self.assertEqual(table[path], digest(path))

    def test_adopted_fits(self):
        for case in CASES:
            with self.subTest(system=case.name):
                file = Path(f"mceg/adoptions/{case.model}.yaml")
                adoption = Adoption.model_validate(read_document(file))
                self.assertEqual(adoption.model.id, case.model)
                self.assertEqual(adoption.connections, connections())
                report = check_adoption(file, root=".", require_connections=True)
                self.assertEqual(report["status"], "PASS", report["checks"])
                self.assertEqual(report["recorded_support"], "supported")
                physical = next(
                    a for a in self.contract.assessments if a.id == case.model + "_adequacy"
                )
                self.assertEqual(physical.status, "unknown")
                receipt = json.loads(Path(f"{RECEIPTS}/{case.model}.json").read_text())
                self.assertEqual(
                    receipt["model_pin"]["sha256"],
                    mathematical_model_digest(self.contract, case.model, adoption.model.revision),
                )
                self.assertEqual(receipt["tolerance"], LIMITS)
                self.assertEqual(receipt["identities"], [c.id for c in connections()])
                self.assertEqual(receipt["cosi_signs"], [1, -1])
                self.assertEqual(receipt["chains"], 4)
                for key, limit in LIMITS.items():
                    self.assertLessEqual(receipt["max_absolute_error"][key], limit)
                self.assertGreater(receipt["wrong_band_max_error_mas"], LIMITS["orbit_mas"])

    def test_separate_physics_and_noise(self):
        for case in CASES:
            model = next(m for m in self.contract.mathematical_models if m.id == case.model)
            names = {r.id for r in model.relations}
            specific = names & {"qlp", "pdcsap", "radius5", "radius6", "prior5", "prior6"}
            self.assertEqual(
                specific,
                {"radius5", "prior5", "qlp"}
                if case.name == "SLB5"
                else {"radius6", "prior6", "pdcsap"},
            )

    def test_tess_flux_cannot_drive_gaia(self):
        data = self.contract.model_dump()
        for model in data["mathematical_models"]:
            ratio = next(r for r in model["relations"] if r["id"] == "gaia_ratio")
            ratio["quantities"].update(wd_G="wd_T", star_G="star_T")
        # Units and model structure still match. Only the independent algebra
        # and the archived model pins can detect this change at this level.
        changed = ContractV06.model_validate(data)
        tests = {t.id: t for t in connections()}
        for model in changed.mathematical_models:

            def status(key):
                return check_connection(changed, model, tests[key])["status"]

            self.assertEqual(status("g_light_to_orbit"), "FAIL")
            self.assertEqual(status("tess_full_depth"), "PASS")

    def test_second_jacobian_breaks_the_potential(self):
        data = self.contract.model_dump()
        eq = next(eq for eq in data["equations"] if eq["id"] == "potential")
        post, jac = sp.symbols("logpost jac")
        eq["sympy"] = equality("U", -post - 2 * jac)
        changed = ContractV06.model_validate(data)
        test = next(c for c in connections() if c.id == "inclination_to_potential")
        for model in changed.mathematical_models:
            self.assertEqual(check_connection(changed, model, test)["status"], "FAIL")


if __name__ == "__main__":
    unittest.main()

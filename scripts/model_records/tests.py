"""Run with the MCEG environment, without importing the numerical provider."""

import json
from pathlib import Path
import unittest

import sympy as sp
from mceg.adoption import Adoption, check_adoption
from mceg.connections import check_connection
from mceg.schema_v05 import mathematical_model_digest
from mceg.schema_v06 import ContractV06
from mceg.validator import load_contract, read_document

from .cases import CASES
from .definitions import equality
from .generate import CONTRACT, RECEIPTS
from .verification import connections, LIMITS


class AdoptedModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.contract = load_contract(CONTRACT)

    def test_adopted_fits(self):
        for case in CASES:
            with self.subTest(system=case.name):
                file = Path(f"mceg/adoptions/{case.model}.yaml")
                adoption = Adoption.model_validate(read_document(file))
                self.assertEqual(adoption.model.id, case.model)
                self.assertEqual(adoption.connections, connections())
                report = check_adoption(file, root=".")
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

"""Scientific and numerical checks for the held-out phase-curve analysis."""
import ast
import json
import unittest
import numpy as np
from .inputs import InputBundle
from .core import (Prediction, Projection, Spectra, AU_KMS, C_AUDAY, GM,
                   bin_values, exclusion_mask, geometry, load_blocks, rv_shape)


class PhaseCheckTests(unittest.TestCase):
    input_manifest = None

    @classmethod
    def setUpClass(cls):
        cls.inputs = InputBundle(manifest=cls.input_manifest)
        cls.manifest = cls.inputs.verify()
        cls.prediction = Prediction(draws=16, inputs=cls.inputs)

    def test_exact_frozen_rv_reference(self):
        # Execute only the two pure functions from the hashed, previously used
        # NumPy orbit implementation; its file I/O and WD model are not imported.
        tree = ast.parse(self.inputs.path("reference/joint_slb/model.py").read_text())
        funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ["orbit", "radial_velocity"]]
        epoch_node = next(n for n in tree.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "EPOCH" for t in n.targets))
        epoch = ast.literal_eval(epoch_node.value)
        namespace = dict(np=np, EPOCH=epoch, GM=GM, AU_KMS=AU_KMS, C_AUDAY=C_AUDAY)
        exec(compile(ast.Module(body=funcs, type_ignores=[]), "frozen_orbit_reference", "exec"), namespace)
        p = dict(self.prediction.full_median, node=.81, gamma=36.57)
        times = np.linspace(1325., 4025., 219)
        expected = namespace["radial_velocity"](times-self.prediction.tref+epoch, p)-p["gamma"]
        actual = geometry(p)[3]*rv_shape(times, p, self.prediction.tref)
        np.testing.assert_allclose(actual, expected, atol=2e-8, rtol=0.)

    def test_approaching_star_is_brighter(self):
        p = dict(self.prediction.full_median, h=0., k=0., lambda0=np.pi/2)
        times = self.prediction.tref+p["period"]*np.array([.25, .75])
        np.testing.assert_allclose(-rv_shape(times, p, self.prediction.tref), [1., -1.], atol=1e-10)

    def test_exposure_approximation(self):
        prediction = self.prediction
        time = prediction.t0+np.linspace(0, prediction.period, 37)
        exposure = 10/1440
        midpoint = prediction.curves(time, exposure)
        nodes, weights = np.polynomial.legendre.leggauss(5)
        integrated = {key:np.zeros_like(midpoint[key]) for key in ["beam", "ellip"]}
        for node, weight in zip(nodes, weights/2):
            curve = prediction.curves(time+node*exposure/2)
            for key in integrated:
                integrated[key] += weight*curve[key]
        self.assertLess(np.max(abs(midpoint["beam"]-integrated["beam"])), .001)
        np.testing.assert_allclose(midpoint["ellip"], integrated["ellip"], atol=1e-8)

    def test_spectrum_matches_independent_band_integral(self):
        # Earlier direct 0.1-Angstrom Doppler-shift integration, without
        # temperature-grid coefficient interpolation, gave this coefficient.
        actual = self.prediction.spectra.coefficient(6630.)
        self.assertAlmostEqual(float(actual), 2.8749101410603632, places=5)
        self.assertAlmostEqual(float(self.prediction.spectra.blackbody([6630.])[0]), 3.0328690875650905, places=5)
        with self.assertRaises(ValueError):
            self.prediction.spectra.coefficient(5900.)

    def test_no_photometry_enters_the_prediction(self):
        class RecordingInputs(InputBundle):
            def __init__(self):
                super().__init__(manifest=PhaseCheckTests.input_manifest)
                self.accessed = []
            def path(self, alias):
                self.accessed.append(str(alias))
                return super().path(alias)
        inputs = RecordingInputs()
        prediction = Prediction(draws=8, inputs=inputs)
        prediction.curves([1400., 1500.])
        self.assertFalse(any(alias.startswith("lightcurves/") for alias in inputs.accessed))

    def test_projection_equals_joint_weighted_fit(self):
        rng = np.random.default_rng(1947)
        t = np.sort(rng.uniform(0, 26, 431))
        z = (t-t.mean())/np.ptp(t)
        angle = 2*np.pi*t/21.7053
        signal = np.column_stack([np.sin(angle), -np.cos(2*angle), np.cos(angle), np.sin(2*angle)])
        baseline = np.column_stack([np.ones(len(t)), z, z*z])
        err = rng.uniform(180., 400., len(t))
        truth = np.array([420., 50., -13., 7.])
        y = signal@truth+baseline@np.array([1300., -2500., 600.])+rng.normal(0., err)
        block = dict(time=t, values={"sap":y}, errors={"sap":err})
        projection = Projection(block, order=2)
        X, yw = projection.whiten(signal), projection.whiten(y)
        coefficient = np.linalg.solve(X.T@X, X.T@yw)
        whole = np.column_stack([signal, baseline])/err[:, None]
        expected = np.linalg.lstsq(whole, y/err, rcond=None)[0][:4]
        np.testing.assert_allclose(coefficient, expected, atol=1e-9)
        np.testing.assert_allclose(np.linalg.inv(X.T@X), np.linalg.inv(whole.T@whole)[:4, :4], atol=1e-7)
        # An exact, arbitrary instrumental baseline leaves zero residual and
        # cannot manufacture an orbital curve through the display operator.
        np.testing.assert_allclose(projection.flux(baseline@np.array([1300., -2500., 600.])), 0., atol=1e-9)
        np.testing.assert_allclose(projection.flux(np.zeros_like(t)), 0., atol=0.)

    def test_window_boundaries_and_secondary(self):
        fid = dict(events=[dict(sector=7, center=100.)], half_window_days=1.)
        times = np.array([98.9, 99.05, 100., 101.05, 104., 110.95])
        excluded, old = exclusion_mask(times, .01, 7, fid, 100.1, 21.7)
        np.testing.assert_array_equal(old, [False, True, True, False, False, False])
        np.testing.assert_array_equal(excluded, [False, True, True, True, False, True])

    def test_no_internal_cadence_gap_in_bins(self):
        cadence = 2/1440
        time = np.arange(15)*cadence
        time = np.delete(time, 2)
        t, _, _, exposure, _ = bin_values(time, {"y":np.ones(len(time))}, {"y":np.ones(len(time))}, cadence)
        self.assertTrue(np.all(t > 5*cadence))
        self.assertTrue(np.all(exposure <= 10/1440+1e-12))

    def test_native_ten_minute_cadence_is_not_merged(self):
        cadence = 10/1440
        time = 1400+np.arange(100)*cadence*.9999
        t, _, _, exposure, counts = bin_values(time, {"y":np.ones(100)}, {"y":np.ones(100)}, cadence)
        np.testing.assert_array_equal(t, time)
        np.testing.assert_array_equal(counts, np.ones(100))
        np.testing.assert_allclose(exposure, cadence)

    def test_real_selection_has_no_fiducial_overlap(self):
        blocks, audit = load_blocks(self.manifest, self.prediction)
        fid = json.loads(self.inputs.path("fiducial_manifest.json").read_text())
        self.assertEqual(len(blocks), 40)
        self.assertEqual(sum(r["fiducial_window_overlap"] for r in audit), 0)
        self.assertGreater(sum(r["fiducial_window_native_excluded"] for r in audit), 10000)
        for block in blocks:
            excluded, _ = exclusion_mask(block["time"], 0., block["sector"], fid, self.prediction.t0, self.prediction.period)
            self.assertFalse(excluded.any())


if __name__ == "__main__":
    unittest.main()

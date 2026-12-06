"""Independent dense-Gaussian and input-accounting checks for the joint likelihood.

Run ``python -m joint_slb.test_likelihood``. These are numerical/model-contract
checks, not evidence for posterior convergence or an astrophysical detection.
"""
import copy
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from . import data as data_module
from .data import load_data
from .fit import JointLikelihood, initial, ou_whiten, phot_loglike
from .model import EPOCH, orbit, radial_velocity

METRICS = {}


class LikelihoodValidation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_data(write_manifest=False)

    def test_ou_innovations_against_dense_cholesky(self):
        rng = np.random.default_rng(20261206)
        time = np.cumsum(rng.uniform(.0001, .03, 73))
        variance = rng.uniform(.4, 2., len(time)) * 1e-8
        matrix = rng.normal(size=(len(time), 5))
        errors = []
        for amp, tau in [(0., .1), (3e-4, .02), (1e-3, 2.), (1e-5, .3)]:
            covariance = np.diag(variance) + amp**2*np.exp(-abs(time[:,None]-time[None,:])/tau)
            chol = np.linalg.cholesky(covariance)
            expected = solve_triangular(chol, matrix, lower=True)
            actual, logdet = ou_whiten(time, variance, amp, tau, matrix)
            np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-9)
            self.assertAlmostEqual(logdet, 2*np.log(np.diag(chol)).sum(), places=10)
            errors.append(float(np.max(abs(actual-expected))/np.max(abs(expected))))
        METRICS['ou_whitening_max_relative_error'] = max(errors)

    def test_baseline_marginalization_against_dense_covariance(self):
        rng = np.random.default_rng(981)
        t = EPOCH + np.cumsum(rng.uniform(.005, .04, 51)) - .5
        center = float(np.mean(t)); x = t-center
        physical = 1 + .001*np.exp(-.5*(x/.08)**2)
        error = rng.uniform(1e-4, 3e-4, len(t))
        p = initial()
        p.update(log_phot_jitter=np.log(1.1e-4), log_red_amp=np.log(3.7e-4), log_red_tau=np.log(.17))
        design = physical[:,None]*np.column_stack([np.ones(len(t)), x, x*x])
        covariance = np.diag(error**2+np.exp(2*p['log_phot_jitter']))
        covariance += np.exp(2*p['log_red_amp'])*np.exp(-abs(t[:,None]-t[None,:])/np.exp(p['log_red_tau']))
        # Independently integrate the Gaussian coefficient prior as extra covariance.
        marginalized = covariance + .02**2*(design@design.T)
        residual = rng.multivariate_normal(np.zeros(len(t)), covariance) + design@np.array([.001,-.002,.003])
        event = dict(time=t, flux=physical+residual-1, error=error, center=center,
                     exposure=np.full(len(t), .005))
        chol = cho_factor(marginalized, lower=True)
        alpha = cho_solve(chol,residual)
        expected_ll = -.5*(residual@alpha + 2*np.log(np.diag(chol[0])).sum() + len(t)*np.log(2*np.pi))
        expected_prediction = physical + .02**2 * design@(design.T@alpha)
        with patch('joint_slb.fit.light_curve',return_value=physical):
            ll,prediction,_ = phot_loglike(event,p,return_fit=True)
        self.assertAlmostEqual(ll,expected_ll,places=7)
        np.testing.assert_allclose(prediction,expected_prediction,atol=1e-11,rtol=0)
        METRICS['marginalized_baseline_loglike_absolute_error'] = float(abs(ll-expected_ll))
        METRICS['conditional_baseline_prediction_max_error'] = float(np.max(abs(prediction-expected_prediction)))

    def test_gaia_node_ambiguity_full_vector(self):
        p = initial(); p.update(h=.011,k=-.007,node=2.9,lambda0=1.57)
        equivalent = dict(p, h=-p['h'],k=-p['k'],node=p['node']+np.pi,lambda0=p['lambda0']+np.pi)
        a = JointLikelihood(self.data,branch=0,gaia_full=True)
        b = JointLikelihood(self.data,branch=1,gaia_full=True)
        delta = a.gaia_prediction(p)-b.gaia_prediction(equivalent)
        for i in (3,7):delta[i]=(delta[i]+np.pi)%(2*np.pi)-np.pi
        np.testing.assert_allclose(delta,0.,atol=2e-14,rtol=0)
        t = EPOCH+np.linspace(0,1,51)*p['period']
        sky,z = orbit(t,p)[0][...,:2],orbit(t,p)[0][...,2]
        other = orbit(t,equivalent)[0]
        np.testing.assert_allclose(sky,other[...,:2],atol=2e-14,rtol=0)
        np.testing.assert_allclose(z,-other[...,2],atol=2e-14,rtol=0)
        # RV resolves the sky-plane degeneracy: the radial motions are opposite.
        np.testing.assert_allclose(radial_velocity(t,p,False)-p['gamma'],
                                   -(radial_velocity(t,equivalent,False)-p['gamma']),atol=1e-12,rtol=0)
        METRICS['gaia_branch_vector_max_error'] = float(np.max(abs(delta)))

    def test_gaia_default_is_marginal_covariance(self):
        likelihood = JointLikelihood(self.data)
        np.testing.assert_array_equal(likelihood.gaia_indices,[0,1,2,3,6,7])
        p = initial();g = self.data['gaia'];delta = likelihood.gaia_prediction(p)-g['mean']
        for i in (3,7):delta[i]=(delta[i]+np.pi)%(2*np.pi)-np.pi
        ix = likelihood.gaia_indices
        covariance = g['cov'][np.ix_(ix,ix)]
        expected = float(delta[ix]@np.linalg.solve(covariance,delta[ix]))
        components = likelihood.components(p)
        self.assertAlmostEqual(components['gaia_chi2'],expected,places=8)
        METRICS['gaia_default_dimension'] = len(ix)

    def test_joint_gaia_solution_rejected_before_combination(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp);path = root/'data/raw/full_main_assembled.csv';path.parent.mkdir(parents=True)
            with path.open('w') as f:
                writer = csv.DictWriter(f,fieldnames=['source_id','solution_type'])
                writer.writeheader();writer.writerow(dict(source_id=data_module.SOURCE_ID,solution_type='AstroSpectroSB1'))
            data_module.load_gaia.cache_clear()
            try:
                with patch.object(data_module,'ROOT',root):
                    with self.assertRaisesRegex(ValueError,'astrometry-only'):
                        data_module.load_gaia()
            finally:
                data_module.load_gaia.cache_clear()

    def test_real_input_accounting_and_finite_likelihood(self):
        data = self.data;p = initial();likelihood = JointLikelihood(data)
        identifiers = [(e['sector'],e['kind'],e['cycle']) for e in data['phot']]
        self.assertEqual(len(identifiers),len(set(identifiers)))
        self.assertEqual(len(data['rv']['time']),40)
        self.assertTrue(all(e['provenance'] in ['SPOC','TESS-SPOC'] for e in data['phot']))
        self.assertTrue(any(e['sector']==97 and e['provenance']=='QLP' for e in data['manifest']['excluded']))
        components = likelihood.components(p)
        self.assertTrue(all(np.isfinite(v) for v in components.values()))
        self.assertTrue(np.isfinite(likelihood.log_prior(p)))
        self.assertAlmostEqual(likelihood.log_likelihood(p),sum(components[k] for k in ['phot','rv','gaia']),places=10)
        rv = data['rv'];variance = rv['error']**2+np.exp(2*p['log_rv_jitter'])
        residual = rv['velocity']-radial_velocity(rv['time'],p)
        expected = -.5*np.sum(residual**2/variance+np.log(2*np.pi*variance))
        self.assertAlmostEqual(components['rv'],expected,places=12)
        METRICS['photometric_events'] = len(data['phot'])
        METRICS['photometry_points'] = sum(len(e['time']) for e in data['phot'])
        METRICS['rv_epochs'] = len(rv['time'])
        METRICS['initial_components'] = components

    def test_derived_rv_mass_not_an_additional_constraint(self):
        # Deliberately incompatible derived/catalogue masses must not affect this model.
        changed = copy.deepcopy(self.data)
        changed['rv']['mass_function_msun'] = 100.
        changed['rv']['companion_mass_msun'] = 100.
        changed['star']['gaia']['mass_flame'] = 100.
        p = initial();original = JointLikelihood(self.data);modified = JointLikelihood(changed)
        self.assertEqual(original.log_prior(p),modified.log_prior(p))
        self.assertEqual(original.log_likelihood(p),modified.log_likelihood(p))
        METRICS['no_duplicate_rv_mass_or_flame_prior'] = True


if __name__ == '__main__':
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(LikelihoodValidation)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    output = data_module.BASE/'joint_model/likelihood_validation.json'
    output.parent.mkdir(exist_ok=True)
    METRICS.update(passed=result.wasSuccessful(),tests_run=result.testsRun,
                   caveat='Numerical likelihood checks only; no posterior or astrophysical convergence is implied.',
                   code_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')})
    output.write_text(json.dumps(METRICS,indent=2,allow_nan=False)+'\n')
    raise SystemExit(0 if result.wasSuccessful() else 1)

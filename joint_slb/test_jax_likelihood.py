"""Independent checks of the JAX likelihood, prior transform and gradients."""
import hashlib
import json
from pathlib import Path
import unittest
import numpy as np
import jax
import jax.numpy as jnp
from scipy.linalg import solve_triangular
from .data import load_data, BASE
from .fit import JointLikelihood, initial, KEYS, SPECS
from .jax_fit import (JaxJointLikelihood,ou_whiten,_event_likelihood,
                      unconstrained_to_physical,physical_to_unconstrained)

METRICS={}


class JaxLikelihoodValidation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=load_data(write_manifest=False)
        cls.target=JaxJointLikelihood(cls.data)
        cls.reference=JointLikelihood(cls.data)

    def test_masked_ou_matches_dense(self):
        rng=np.random.default_rng(7);n=38
        t=np.cumsum(rng.uniform(.001,.05,n));v=rng.uniform(.3,1.2,n)*1e-7
        y=rng.normal(size=(n,4));amp=3e-4;tau=.23
        dense=np.diag(v)+amp*amp*np.exp(-abs(t[:,None]-t[None,:])/tau)
        chol=np.linalg.cholesky(dense);expected=solve_triangular(chol,y,lower=True)
        padded=np.pad(y,((0,9),(0,0)))
        actual,ld=jax.jit(ou_whiten)(jnp.asarray(np.r_[t,np.repeat(t[-1],9)]),
                  jnp.asarray(np.r_[v,np.ones(9)]),amp,tau,jnp.asarray(padded),
                  jnp.asarray(np.r_[np.ones(n,bool),np.zeros(9,bool)]))
        np.testing.assert_allclose(actual[:n],expected,rtol=2e-12,atol=2e-9)
        np.testing.assert_array_equal(actual[n:],0)
        self.assertAlmostEqual(float(ld),2*np.log(np.diag(chol)).sum(),places=10)
        METRICS['masked_ou_max_relative_error']=float(np.max(abs(actual[:n]-expected))/np.max(abs(expected)))

    def test_marginalization_matches_dense(self):
        rng=np.random.default_rng(38);n=47;t=np.sort(rng.uniform(-1,1,n))
        f=1+.001*np.exp(-.5*(t/.08)**2);err=np.full(n,2e-4);p=initial()
        X=f[:,None]*np.column_stack([np.ones(n),t,t*t])
        C=np.diag(err*err+np.exp(2*p['log_phot_jitter']))
        C+=np.exp(2*p['log_red_amp'])*np.exp(-abs(t[:,None]-t[None,:])/np.exp(p['log_red_tau']))
        C+=.02**2*X@X.T;res=rng.normal(size=n)*3e-4
        chol=np.linalg.cholesky(C);w=solve_triangular(chol,res,lower=True)
        expected=-.5*(w@w+2*np.log(np.diag(chol)).sum()+n*np.log(2*np.pi))
        actual=jax.jit(_event_likelihood)(jnp.asarray(t),jnp.asarray(f+res-1),jnp.asarray(err),
                    0.,jnp.ones(n,bool),jnp.asarray(f),p)
        self.assertAlmostEqual(float(actual),expected,places=7)
        METRICS['dense_marginal_loglike_error']=float(abs(actual-expected))

    def test_prior_and_coordinate_jacobian(self):
        p=initial();p.update(h=.011,k=-.009,t2=8123.,log_red_tau=np.log(.4))
        z=physical_to_unconstrained(p);actual,jac=unconstrained_to_physical(z)
        np.testing.assert_allclose([actual[k] for k in KEYS],[p[k] for k in KEYS],rtol=3e-15,atol=2e-12)
        self.assertAlmostEqual(float(self.target.log_prior(actual)),self.reference.log_prior(p),places=11)
        J=jax.jacfwd(lambda x:jnp.array(list(unconstrained_to_physical(x)[0].values())))(z)
        expected=np.linalg.slogdet(np.asarray(J))[1]
        self.assertAlmostEqual(float(jac),expected,places=11)
        METRICS['logit_jacobian_error']=float(abs(jac-expected))
        outside=dict(p,m2=1.3)
        self.assertEqual(float(self.target.log_prior(outside)),-np.inf)

    def test_components_against_reference(self):
        p=json.loads((BASE/'joint_model/fit_summary.json').read_text())['parameters']
        expected=self.reference.components(p)
        actual=jax.jit(self.target.components)(p)
        errors={k:float(actual[k])-expected[k] for k in expected}
        # jaxoplanet replaces reference radial quadrature; tiny flux differences accumulate.
        self.assertLess(abs(errors['phot']),.02)
        for k in ['rv','gaia','rv_chi2','gaia_chi2']:self.assertLess(abs(errors[k]),1e-7)
        METRICS['component_differences_jax_minus_numpy']=errors

    def test_jit_potential_gradients_and_finite_differences(self):
        p=initial();p.update(h=0.,k=0.,t2=8123.)
        z=physical_to_unconstrained(p);evaluate=jax.jit(jax.value_and_grad(self.target.potential))
        value,gradient=evaluate(z)
        self.assertTrue(np.isfinite(value));self.assertTrue(np.isfinite(gradient).all())
        errors={}
        for key in ['h','k','period','m2','t2','log_red_amp','log_red_tau','log_phot_jitter']:
            index=KEYS.index(key);step=2e-5
            plus=np.array(z);minus=np.array(z);plus[index]+=step;minus[index]-=step
            finite=(float(evaluate(jnp.asarray(plus))[0])-float(evaluate(jnp.asarray(minus))[0]))/(2*step)
            error=abs(float(gradient[index])-finite)/max(1.,abs(finite))
            errors[key]=error
            self.assertLess(error,2e-3,key)
        METRICS['relative_finite_difference_errors']=errors
        METRICS['circular_potential']=float(value)
        METRICS['all_21_gradients_finite_at_circular_orbit']=True


def main():
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(JaxLikelihoodValidation))
    files=['jax_fit.py','jax_model.py','test_jax_likelihood.py']
    report=dict(passed=result.wasSuccessful(),tests_run=result.testsRun,metrics=METRICS,
                scope='Likelihood/gradient implementation validation; no posterior convergence claim.',
                code_sha256={n:hashlib.sha256(Path(__file__).with_name(n).read_bytes()).hexdigest() for n in files})
    (BASE/'joint_model/jax_likelihood_validation.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    raise SystemExit(0 if result.wasSuccessful() else 1)

if __name__=='__main__':main()

"""Forward-model parity and automatic-differentiation checks for JAX/NUTS."""
import hashlib
import json
from pathlib import Path
import unittest
import numpy as np
import jax
import jax.numpy as jnp
import jaxoplanet
from . import jax_model as jm, model, wd
from .fit import initial

METRICS={}


def params(**changes):
    return {k:jnp.asarray(v,dtype=jnp.float64) for k,v in (initial()|changes).items()}


class JaxForwardValidation(unittest.TestCase):
    def test_00_first_call_jitted_then_separate_gradient(self):
        jm.quadrature.cache_clear()
        p=params();t=jnp.asarray([[jm.EPOCH-.08,jm.EPOCH+.02],[jm.EPOCH+p['period']/2,jm.EPOCH+20.]])
        first=jax.jit(lambda p:jm.light_curve(t,p,10/1440))(p)
        gradient=jax.jit(jax.grad(lambda p:jnp.sum(jm.light_curve(t,p,10/1440))))(p)
        again=jax.jit(lambda p:jm.light_curve(t+1e-4,p,10/1440))(p)
        self.assertTrue(np.isfinite(np.asarray(first)).all())
        self.assertTrue(np.isfinite(np.asarray(again)).all())
        self.assertTrue(all(np.isfinite(np.asarray(v)).all() for v in gradient.values()))
        self.assertTrue(jax.config.jax_enable_x64)
        METRICS['first_call_jit_separate_grad_no_tracer_leak']=True

    def test_orbit_rv_parity_including_circular(self):
        t=np.linspace(-500.,4100.,101);max_position=max_rv=0.
        for h,k in [(0.,0.),(1e-10,-2e-10),(.03,-.04),(-.09,.08)]:
            p=params(h=h,k=k);plain={n:float(v) for n,v in p.items()}
            a=np.asarray(jm.orbit(t,p)[0]);b=model.orbit(t,plain)[0]
            max_position=max(max_position,float(np.max(abs(a-b))))
            max_rv=max(max_rv,float(np.max(abs(np.asarray(jm.radial_velocity(t,p))-model.radial_velocity(t,plain)))))
        self.assertLess(max_position,2e-12);self.assertLess(max_rv,2e-9)
        METRICS.update(position_parity_max_error=max_position,rv_parity_max_error_kms=max_rv)

    def test_eccentricity_origin_gradient_against_finite_difference(self):
        p=params();t=jnp.array([jm.EPOCH-1.,jm.EPOCH+.03,jm.EPOCH+22.])
        f=jax.jit(lambda v:jnp.sum(jm.radial_velocity(t,dict(p,h=v[0],k=v[1]))*jnp.array([.4,-.3,.7])))
        v=jnp.zeros(2);ad=np.asarray(jax.grad(f)(v));eps=2e-6
        fd=np.array([(float(f(v.at[j].add(eps)))-float(f(v.at[j].add(-eps))))/(2*eps) for j in range(2)])
        np.testing.assert_allclose(ad,fd,rtol=1e-6,atol=2e-7)
        METRICS['circular_hk_rv_gradient_max_error']=float(np.max(abs(ad-fd)))

    def test_lightcurve_parity_primary_secondary(self):
        p=params();plain={k:float(v) for k,v in p.items()}
        t=np.r_[jm.EPOCH+np.linspace(-.16,.16,151),jm.EPOCH+plain['period']/2+np.linspace(-.16,.16,151)]
        f=jax.jit(lambda p:jm.light_curve(t,p,10/1440))
        error=float(np.max(abs(np.asarray(f(p))-model.light_curve(t,plain,10/1440)))*1e6)
        self.assertLess(error,.02)
        METRICS['jaxoplanet_vs_numpy_annular_max_error_ppm']=error

    def test_contact_and_central_gradients(self):
        z=jnp.array([0.,.98,1.,1.02,1.1]);radius=.02
        g=jax.jit(jax.vmap(jax.grad(lambda zz:jm.blocked_flux(zz,radius,.3,.2))))(z)
        self.assertTrue(np.isfinite(np.asarray(g)).all())
        self.assertLess(abs(float(g[0])),1e-10);self.assertEqual(float(g[-1]),0.)
        p=params(cosi=0.,h=0.,k=0.)
        central=jax.jit(jax.grad(lambda p:jm.light_curve(jm.EPOCH,p,0.,light_time=False)))(p)
        self.assertTrue(all(np.isfinite(np.asarray(v)).all() for v in central.values()))
        self.assertLess(abs(float(central['cosi'])),1e-10)
        # A finite-difference check deliberately avoids exact nonsmooth contacts.
        v=jnp.array([.005,.0007,7852.]);times=jnp.array([jm.EPOCH-.105,jm.EPOCH+.02,jm.EPOCH+.11,jm.EPOCH+39.87])
        weights=jnp.array([1.,.3,-.6,.7])
        f=jax.jit(lambda v:jnp.dot(jm.light_curve(times,dict(p,cosi=v[0],h=v[1],t2=v[2]),10/1440),weights))
        ad=np.asarray(jax.grad(f)(v));steps=[1e-6,1e-6,.05]
        fd=np.array([(float(f(v.at[j].add(d)))-float(f(v.at[j].add(-d))))/(2*d) for j,d in enumerate(steps)])
        np.testing.assert_allclose(ad,fd,rtol=2e-3,atol=1e-8)
        METRICS['lightcurve_gradient_max_scaled_error']=float(np.max(abs(ad-fd)/(1e-8+abs(fd))))
        METRICS['contact_gradients_finite']=True

    def test_wd_interpolation_and_knots(self):
        m=np.array([.4,.55,.6,.623,.95,1.2]);temp=np.array([3000.,6523.,10000.,7852.,25000.,40000.])
        np.testing.assert_allclose(jm.radius_solar(m,temp),wd.radius_solar(m,temp),rtol=3e-15)
        for band in ['TESS','G']:
            np.testing.assert_allclose(jm.surface_photon_flux(temp,band),wd.surface_photon_flux(temp,band),rtol=3e-15)
        self.assertTrue(np.isnan(float(jm.radius_solar(.399,7000.))))
        self.assertTrue(np.isnan(float(jm.radius_solar(.6,40001.))))
        at_mass=jax.grad(lambda x:jm.radius_solar(x,7852.))(.6)
        right=(jm.radius_solar(.6000001,7852.)-jm.radius_solar(.6,7852.))/1e-7
        np.testing.assert_allclose(at_mass,right,rtol=3e-6)
        track=wd._tracks()[4]; knot=float(np.exp(track[1][np.argmin(abs(track[1]-np.log(10000.)))]))
        grad=jax.grad(lambda x:jm.radius_solar(.6,x))(knot)
        self.assertTrue(np.isfinite(float(grad)))
        eps=1e-3
        side=[float((jm.radius_solar(.6,knot+eps)-jm.radius_solar(.6,knot))/eps),
              float((jm.radius_solar(.6,knot)-jm.radius_solar(.6,knot-eps))/eps)]
        self.assertLess(min(abs(float(grad)-x) for x in side),1e-11)
        METRICS['wd_grid_knots_finite_one_sided_derivatives']=True


if __name__=='__main__':
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(JaxForwardValidation)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    root=Path(__file__).resolve().parents[1];out=root/'results/full_sample/candidate_272090787/joint_model/jax_model_validation.json'
    receipt=dict(passed=result.wasSuccessful(),tests_run=result.testsRun,metrics=METRICS,
                 packages={'jax':jax.__version__,'jaxoplanet':jaxoplanet.__version__},
                 limitations=['WD grid knots and exact geometric contacts are piecewise-differentiable boundaries, not globally smooth.',
                              'Finite first derivatives and parity checks do not establish NUTS posterior convergence.',
                              'The inverted-transit lens and blackbody atmosphere approximations are unchanged.'],
                 code_sha256={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),root/'joint_slb/jax_model.py']})
    out.write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
    raise SystemExit(0 if result.wasSuccessful() else 1)

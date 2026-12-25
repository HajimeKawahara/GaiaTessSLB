"""Fresh Gaia-only start, signed velocity and clock transport tests."""
import unittest
import numpy as np
from . import epoch_prediction as predict,dynamics
from .rv import fore,rv,wrap


def system(sign=1.,ci=.008,e=.25):
    p,k,w,c,g=31.25,37.,1.13,904.,23.
    tp=c-fore(p,e,w)
    t=np.sort(np.random.default_rng(19007).uniform(-100.,1800.,75))
    angle=np.arange(len(t))*1.7
    s,b=np.sin(angle),np.cos(angle)
    x=(t-900.)/365.
    base=np.array([s,b,x*s,x*b,np.sin(x*np.pi*2.-.2)]).T
    y=dynamics.apparent(t,base,p,e,w,tp,ci)@np.array([-.5,.7,.35,1.5,4.,-.15,.45])
    al=t,y,np.full_like(t,.022),base,9*len(t)
    u=t[::2]
    vel=u,rv((p,sign*k,e,w,tp,g),u),np.full_like(u,.3)
    anchor=dict(p=p+.00021,dp=.001,e=max(e,.01),omega=w+.04,tp=tp+.03)
    star=dict(primary_mass_msun=1.,primary_radius_rsun=1.,inclination_deg=89.)
    return star,anchor,al,vel,(p,k,e,w,tp,c)


class OrbitTests(unittest.TestCase):
    def test_orientation(self):
        for sign in [1.,-1.]:
            star,anchor,al,v,(p,k,e,w,tp,c)=system(sign)
            result=predict.solve(star,anchor,al,v,0.)
            self.assertEqual(len(result),4)
            a,=[r for r in result if r['geometry']=='free' and r['node']=='foreground']
            self.assertTrue(a['jac_ok'] and a['converged'] and a['ordered'])
            self.assertAlmostEqual(a['period_days'],p)
            self.assertAlmostEqual(a['expected_k'],k)
            self.assertAlmostEqual(a['signed_k'],sign*k)
            self.assertAlmostEqual(a['cos_i'],.008)
            self.assertAlmostEqual(a['axis'],np.hypot(.15,.45))
            actual=tp+fore(p,e,w+(np.pi if sign<0 else 0.))
            self.assertAlmostEqual(wrap(a['center_btjd']-actual,p),0.)
            self.assertGreater(a['delta'],0.)
            self.assertGreater(a['sigma_tc'],0.)

    def test_circular_limit(self):
        star,anchor,al,v,(p,k,e,w,tp,c)=system(ci=0.,e=0.)
        result=predict.solve(star,anchor,al,v,0.)
        for r in result:
            self.assertLess(r['chi2'],1.e-5)
            self.assertAlmostEqual(r['eccentricity'],0.,places=5)
            offset=0. if r['node']=='foreground' else .5*p
            self.assertAlmostEqual(wrap(r['center_btjd']-c-offset,p),0.,places=5)
            self.assertAlmostEqual(r['duration_days'],r['central_width_days'],places=5)

    def test_unresolved_node(self):
        star,anchor,al,v,data=system()
        r=predict.solve(star,anchor,al,tuple(x[:8] for x in v),.03)
        self.assertEqual({a['node'] for a in r},{'node0','node1'})
        self.assertTrue(all(not a['velocity_fit'] for a in r))
        self.assertAlmostEqual(r[0]['expected_k'],r[1]['expected_k'])
        self.assertAlmostEqual(r[0]['chi2'],r[1]['chi2'])
        self.assertAlmostEqual(r[1]['parallax'],4.,places=5)
        self.assertLess(r[0]['center_btjd'],r[1]['center_btjd'])
        self.assertNotAlmostEqual(r[0]['central_width_days'],r[1]['central_width_days'])

    def test_covariance_transform(self):
        a=np.array([24.1,1190.,.1,-.15,.01])
        step=np.array([-.007,.005,.0009,-.002,.0002])
        for other in (True,False):
            derivative=predict.jacobian(a,other)
            delta=(predict.event(a+step,other)-predict.event(a-step,other))/2.
            self.assertAlmostEqual((derivative@step)[1],delta,places=6)
            self.assertAlmostEqual((derivative@step)[0],step[0])

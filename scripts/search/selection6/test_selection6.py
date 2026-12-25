"""Selection 6 regressions. Run with python -m unittest scripts.search.selection6.test_selection6."""
import unittest
import numpy as np
from astropy.io import fits
from astropy.time import Time

from scripts.common.pulse_search import fit_pulse, template, search
from scripts.search.selection3_orbits import conjunction, TCB_RATE
from . import CONTROL, FITS, OUT, dump
from .orbits import ORDER, PICK, REF, campbell, covariance, precise, regularize, sample
from .prepare import mass, nss
from . import fast


class Methods(unittest.TestCase):
    def test_scale(self):
        for f in np.logspace(-9,10,80):
            for m in [.31,1.,1.2,29.]:
                x=mass(f,m)
                self.assertAlmostEqual(x**3/(m+x)**2/f,1.,places=8)

    def test_geometry(self):
        # Independently rotate unit semimajor-axis orbits and recover both signs.
        rng=np.random.default_rng(8818)
        w,node=rng.uniform(-np.pi,np.pi,(2,120))
        ci=rng.uniform(-.33,.33,120)
        a=np.exp(rng.normal(size=120))
        z0=a*np.exp(1j*node)*(np.cos(w)+1j*ci*np.sin(w))
        z1=a*np.exp(1j*node)*(-np.sin(w)+1j*ci*np.cos(w))
        axis,i,phi=campbell(z0.real+1j*z1.real,z0.imag+1j*z1.imag)
        np.testing.assert_allclose(axis,a)
        np.testing.assert_allclose(np.cos(np.radians(i)),ci,atol=1.e-14)
        np.testing.assert_allclose(np.sin(phi-w),0,atol=1.e-14)

    def test_reference_phase(self):
        u=np.array([5.,12.,.13,1.245,.8,.9,-.4,.75])
        def exact(v):
            px,p,e,ph,a,b,f,g=v
            return np.array([px,p,e*np.exp(1j*ph),complex(a,f)*np.exp(1j*ph),
                             complex(b,g)*np.exp(1j*ph)])
        delta=np.random.default_rng(1212).normal(size=8)*1.e-6
        numeric=(exact(u+delta)-exact(u-delta))*.5
        np.testing.assert_allclose(np.array(regularize(u,delta)),exact(u)+numeric,atol=2.e-14)
        # A circular periastron gauge displacement must cancel to linear order.
        _,_,_,_,a,b,f,g=u
        u[2]=0
        np.testing.assert_allclose(regularize(u,np.array([0,0,0,2,2*f,2*g,-2*a,-2*b])),
                                   exact(u),atol=1.e-14)

    def test_timing(self):
        p=np.array([11.,80.,520.])
        e=np.array([.0,.25,.67])
        phi=np.array([-.87,1.7,.32])
        w=np.array([.77,-1.,2.05])
        for branch in (0,1):
            t0,b,d,central,_,_=conjunction(p,e,np.full(3,90.),np.degrees(w),
                    p*phi/(2*np.pi),np.ones(3),np.ones(3),REF,branch)
            tc=Time(2457000.,t0,format='jd',scale='tdb').tcb.jd
            M=2*np.pi*(tc-REF)/p-phi
            E=M.copy()
            for _ in range(15):
                E-=(E-e*np.sin(E)-M)/(1-e*np.cos(E))
            x,y=np.cos(E)-e,np.sqrt(1-e**2)*np.sin(E)
            projected=x*np.cos(w)-y*np.sin(w)
            np.testing.assert_allclose(projected,0,atol=5.e-9)
            self.assertTrue(np.all((x*np.sin(w)+y*np.cos(w))*(-1)**branch>0))
            np.testing.assert_allclose(b,0,atol=1.e-6)
            np.testing.assert_allclose(central,d)
            np.testing.assert_allclose(Time(REF+p,format='jd',scale='tcb').tdb.jd
                    -Time(REF,format='jd',scale='tcb').tdb.jd,p*TCB_RATE,rtol=0,atol=1.e-9)

    def test_membership(self):
        blank=dict.fromkeys(['solution_type','supp_type','acc_type','acc_supp_type',
                             'multiple_type','multiple_supp_type'],'')
        rows=[dict(blank,solution_type='SB1'),dict(blank,supp_type='Orbital')]
        self.assertTrue(nss(rows)['nss_astro'])
        self.assertEqual(nss([blank])['nss_class'],'none')
        self.assertEqual(nss(rows[:1])['nss_class'],'other_two_body')
        self.assertEqual(nss([dict(blank,acc_supp_type='Acceleration7')])['nss_class'],'acceleration')
        self.assertEqual(nss([dict(blank,multiple_type='OrbitalAlternativeMultiple')])['nss_class'],'multiple')

    @unittest.skipUnless((OUT/'local_snr.so').is_file(),'build the optional native scanner')
    def test_scan(self):
        rng=np.random.default_rng(11985)
        for dt in (1/48,1/144):
            t=np.arange(1000,1009,dt)
            t=t[(t<1004)|(t>1004.25)]
            y=rng.normal(0,.001,len(t))+.0003*(t-t.mean())**2
            y+=.01*template(t,1002.,.21)-.015*template(t,1006.8,.5)
            y[80:83]=.15
            y[23:29]=np.nan
            for d in (.09,.21,.5,1.2):
                c=np.arange(t[0]+1,t[-1]-1,dt*2)
                a=fast.scan(t,y,c,d,dt)
                b=[(fit_pulse(t,y,x,d,bin_days=dt) or {}).get('local_snr',np.nan) for x in c]
                np.testing.assert_allclose(a,b,atol=1.e-9,rtol=1.e-9,equal_nan=True)
            for flux in [y,-y]:
                a=fast.search(t,flux,[.21,.5],dt)[0]
                b=search(t,flux,[.21,.5],dt)[0]
                self.assertEqual([(k['center_btjd'],k['sign']) for k in a],
                                 [(k['center_btjd'],k['sign']) for k in b])
                np.testing.assert_allclose([v['score'] for v in a],[v['score'] for v in b],atol=1.e-8)


@unittest.skipUnless(FITS.is_file() and (OUT/'rows.npy').is_file(),'needs downloaded data')
class Catalogue(unittest.TestCase):
    def test_full_parent(self):
        result=audit()
        self.assertLess(result['axis_relative'],1.e-12)
        self.assertLess(result['inclination_deg'],5.e-6)
        self.assertLess(result['omega_modulo_180_deg'],1.e-10)
        self.assertLess(result['phase_cycles'],1.e-7)
        self.assertLess(result['mass_function_relative'],2.e-7)

    def test_draws(self):
        with fits.open(FITS) as h:
            d=h[1].data.view(np.recarray)
            ids=d['source_id'].astype('i8')
            for sid in set(CONTROL)|set(precise()):
                r=d[np.searchsorted(ids,sid)]
                self.assertEqual(sid,int(r['source_id']))
                np.linalg.cholesky(covariance(r))
                if sid in precise():
                    np.testing.assert_array_equal(covariance(r),precise()[sid][np.ix_(PICK,PICK)])
                z=sample(r,dict(mass_flame=1,radius_flame=1),n=256)
                n=len(z['period'])//2
                np.testing.assert_array_equal(z['period'][:n],z['period'][n:])
                self.assertTrue((z['duration']<=z['duration_central']).all())
                self.assertTrue((z['detached'][z['usable']]).all())
                self.assertTrue((z['impact'][z['usable']]<1).all())
                self.assertTrue((z['amplitude'][z['usable']]>0).all())


def audit():
    with fits.open(FITS) as h:
        assert tuple(h[1].header[f'CORRP{i:02d}'] for i in range(12))==ORDER
        d=h[1].data.view(np.recarray)[np.load(OUT/'rows.npy')]
        a,b,f,g=[d[x+'_mas'].astype(float) for x in 'ABFG']
        axis,inc,w=campbell(a+1j*f,b+1j*g)
        fm=(axis/d['parallax_corrected_mas'])**3/(d['period_days']/365.25)**2
        return dict(rows=len(d),precision_ids=len(set(d['source_id'])&set(precise())),
                    axis_relative=float(np.max(abs(axis/d['a0_mas']-1))),
                    inclination_deg=float(np.max(abs(inc-d['inclination_deg']))),
                    omega_modulo_180_deg=float(np.max(abs((np.degrees(w)-d['arg_periastron_deg']+90)%180-90))),
                    phase_cycles=float(np.max(abs((d['t_periastron_days']/d['period_days']
                                                    -d['phi_peri_rad']/(2*np.pi)+.5)%1-.5))),
                    mass_function_relative=float(np.max(abs(fm/d['mass_function_msun']-1))))


if __name__=='__main__':
    unittest.main()

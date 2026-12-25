"""Check UTC-independent Gaia time stamps, quality, windows and visits."""
import unittest
import numpy as np
from astropy.time import Time
from .gaia_light import btjd,flag_array,samples,measure


class GaiaLightTests(unittest.TestCase):
    def test_epoch(self):
        a=np.array([1500.,2132.12,2500.46,3560.09])
        target=Time(2455197.5+a,format='jd',scale='tcb').tdb.jd-2457000.
        np.testing.assert_allclose(btjd(a),target,rtol=0.,atol=6.e-10)
        self.assertLess(float(btjd(2000.)),197.5)

    def test_flags(self):
        self.assertEqual(flag_array('(2, 1)',2),[2,1])
        self.assertEqual(flag_array('[0,0]',2),[0,0])
        inp=[]
        for i,flag in enumerate((0,128,256,8192)):
            row=dict(transit_id=str(11+i),transit_acq_flags='8',transit_proc_flags='12',
                     phot_ccd_proc_flags=str(tuple([flag]*12)),xp_ccd_info_flags='(0, 0)',g_n_obs='8')
            for k in ('g','bp','rp'):
                row.update({k+'_obs_time':str(2100+i),k+'_flux':'211.',k+'_flux_error':'0.45'})
            inp.append(row)
        values=samples('42','123',inp)
        for b in ('g','bp','rp'):
            v=[r for r in values if r['band']==b]
            self.assertEqual([r['use'] for r in v],[True,True,False,False])
            self.assertEqual([r['source_outlier'] for r in v],[False,True,False,False])
            self.assertTrue(v[1]['strict'])

    def test_clipped_and_grouped(self):
        def point(j,t,y):
            return dict(source_id='5',tic_id='',use=True,transit_id=str(j),btjd=t,
                        band='g',flux=y,flux_error=2.,source_outlier=False)
        event=dict(source_id='5',tic_id='',clock='5.1',period_days=10.,center_btjd=25.,width_days=.4)
        pts=[point(j,22.+10*j,1000.) for j in range(16)]
        pts+=[point(17,15.1,1010.),point(18,14.9,1010.),point(19,35.0,1003.),point(20,25.3,2000.)]
        row,hits=measure(event,'g',pts,'use')
        self.assertEqual((row['usable'],row['inside'],row['off'],row['visits']),(20,3,16,2))
        self.assertAlmostEqual(row['ppm'],23000./3.)
        self.assertEqual([v['cycle'] for v in hits],[-1,-1,1,0])
        self.assertAlmostEqual(row['min_loo_snr'],3/np.hypot(2.,1.2533141373155*.5))
        self.assertAlmostEqual(row['max_loo_snr'],10/np.hypot(np.sqrt(2.),1.2533141373155*.5))
        self.assertNotIn('snr',measure(event,'g',pts[-4:],'use')[0])
        self.assertNotIn('snr',measure(event,'rp',pts,'use')[0])

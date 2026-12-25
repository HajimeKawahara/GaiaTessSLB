"""Numerical controls for the wide survey and the earlier pixel measurements."""
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.pixels.tic52869343 import pulse

from . import earlier_difference as ed,earlier_frames as ef,wide_review as wr,wide_panel as wp


class PixelChecks(unittest.TestCase):
    def test_archive_id(self):
        directory,name=ef.address(dict(number='7190639',mission='Kepler',part='all',
            file='kplr007190639-2009259160929_llc.fits'))
        self.assertEqual(directory,'kepler/target_pixel_files/0071/007190639/')
        self.assertEqual(name,'kplr007190639-2009259160929_lpd-targ.fits.gz')
        directory,name=ef.address(dict(number='212687542',mission='K2',part='6',
            file='ktwo212687542-c06_llc.fits'))
        self.assertEqual(directory,'k2/target_pixel_files/c6/212600000/87000/')
        self.assertEqual(name,'ktwo212687542-c06_lpd-targ.fits.gz')

    def test_simultaneous_projection(self):
        rng=np.random.default_rng(592)
        n=251
        t=np.arange(n)*.02-2.5
        template=pulse(t,.37,.02)
        b=rng.normal(size=(n,3))
        signal=np.array([12.5,-173.,82.])
        trend=b@rng.normal(size=(3,3))+np.vander(t,3)@rng.normal(size=(3,3))
        q=SimpleNamespace(t=t,cad=.02,basis=b,y=trend+np.outer(template,signal),error=np.ones((n,3)))
        for mask in [None,(.6,.3),(-.5,.27)]:
            pixels,err,norm,count,efficiency,coverage=ed.contrast(q,0.,.37,1.5,mask)
            np.testing.assert_allclose(pixels,signal,rtol=1.e-12)
            np.testing.assert_allclose(err,1/norm)
            self.assertGreater(count,90)
            self.assertAlmostEqual(coverage,1.)
            self.assertLessEqual(efficiency,1.)
        self.assertIsNone(ed.contrast(q,2.5,.37,1.5,None))
        self.assertIsNone(ed.contrast(q,0.,.37,.2,None))

    def test_off_time_limits(self):
        v=ed.calibrated(5.,np.array([1.,2.,3.,10.,15.]),9.)
        self.assertAlmostEqual(v['ppm'],2.)
        self.assertEqual(v['error'],9.)
        self.assertAlmostEqual(v['tail'],.5)
        self.assertEqual(ed.calibrated(2.,np.zeros(30),0.),{})

    def test_omit_one_and_missing(self):
        rows=[dict(status='measured',profile_ppm=x,profile_error=e,sector=i,
                   cycle=i,location_tail=.5,masked=False) for i,(x,e) in enumerate([(10.,5.),(6.,2.),(3.,2.)])]
        rows.append(dict(status='sampling',masked=True))
        s=ed.stack(rows)
        self.assertEqual(s['measured'],3)
        self.assertEqual(s['masked'],1)
        self.assertEqual(s['profile_peak_cycle'],1)
        self.assertAlmostEqual(s['profile_drop1'],(10/25+3/4)/np.sqrt(1/25+1/4))


class SurveyChecks(unittest.TestCase):
    def test_nested_populations(self):
        a=dict(control_tic='',no_astro_two_body='True',new_source='True',
               no_nss_solution='True',no_nss_solution_or_multiplicity='True')
        self.assertEqual(set(wr.groups(a)),{'all','new','no_astrometry','no_nss','no_multiplicity'})
        self.assertEqual(tuple(wr.groups(dict(a,control_tic='10001'))),('reference',))
        self.assertIn('other_nss',wr.groups(dict(a,no_nss_solution='False')))

    def test_calibration_includes_no_pair(self):
        source=dict(control_tic='',no_astro_two_body='False',new_source='False')
        pool=wr.Pool({'7':source.copy(),'8':source.copy(),'9':dict(source,control_tic='11')},3)
        for s,score,ctrl in [('7',6.,[1.,7.,3.]),('9',10.,[55.,55.,55.])]:
            test=dict(source_id=s,test_id=s+'.up',tic_id='11',score=score,tail=.5,sign='1',shape='False')
            shifts=np.array([[x,-10000.] for x in [score,*ctrl]])
            pool.assess(s,'pair',shifts,[test])
        empty=np.array([[-10000.,-10000.],[6.,0.],[0.,0.],[0.,8.]])
        pool.assess('8','pair',empty,[])
        margin=pool.evaluate('all','pair',0,6.)
        self.assertEqual(margin['ge'],2)
        self.assertEqual(margin['tail'],.75)
        self.assertEqual(margin['either_tail'],1.)
        self.assertEqual(pool.maximum['reference','pair'][0,0],10.)
        with self.assertRaises(AssertionError):
            pool.assess('8','pair',empty,[])

    def test_independent_physical_and_shape_labels(self):
        r=dict(ranked='True',shape='True',matched='False',strict='True',elsewhere='False')
        flags=wr.flags(r,'pair')
        self.assertFalse(flags['sampled'])
        self.assertTrue(flags['pass_cuts'])
        self.assertFalse(flags['away_pass'])
        q=dict(r,pass_cuts='False',statistic='pair',tail='.005',z='6')
        self.assertEqual(wp.labels(q),['strong'])
        self.assertEqual(wp.labels(dict(q,matched='True',away='3',tail='.3')),['draw'])
        self.assertEqual(wp.labels(dict(q,tail='.0051')),[])


class FollowupChecks(unittest.TestCase):
    def test_single_epoch_keeps_the_observed_cycle(self):
        from .aligned_orbits import at_observation
        import tempfile
        from pathlib import Path
        import gzip
        import json
        for offset in ('69','-4','0','2 8'):
            with self.subTest(offset=offset),tempfile.TemporaryDirectory() as folder:
                path=Path(folder)
                (path/'fits').mkdir()
                event=dict(center_btjd='939.74641309725',period_days='37.814913474672',
                           cycles=offset,n_epochs=str(len(offset.split())),test_id='demo')
                true=[float(event['center_btjd'])+int(n)*float(event['period_days']) for n in offset.split()]
                def run(task):
                    _,q,root,_=task
                    if len(true)==1:
                        self.assertEqual(int(q['cycles']),0)
                        self.assertAlmostEqual(float(q['center_btjd']),true[0])
                    else:
                        self.assertEqual(q,event)
                    with gzip.open(root/'fits/demo.json.gz','wt') as f:
                        json.dump(dict(test_id='demo',record=dict(centers=true)),f)
                    return dict(q,status='measured',first_btjd=true[0],last_btjd=true[-1]),{},{}
                result,_,_=at_observation(({},event,path,False),run)
                self.assertEqual(result['cycles'],offset)
                self.assertEqual(result['center_btjd'],event['center_btjd'])
                self.assertAlmostEqual(result['first_btjd'],true[0])

    def test_mask_does_not_move_onto_pulse(self):
        from . import wide_bias as wb
        # One wedge of an eclipse before the pulse can lift the apparent baseline-subtracted peak.
        t=np.arange(-1.45,1.46,.01)
        h=pulse(t,.35,.01)
        noise=np.random.default_rng(914).normal(size=len(t))
        eclipse=np.where(abs(t+.44)<.065,-1700.,0.)
        y=12.+3*t-2*t**2+noise+eclipse
        before=wb.window(t,y,0.,.01,.35,1.25)
        after=wb.window(t,y+400.*h,0.,.01,.35,1.25)
        self.assertGreater(before['low'],9)
        self.assertLess(abs(before['clipped']/before['clipped_norm']),1.)
        self.assertGreater(before['plain']/before['plain_norm'],30.)
        for k in ('low','high','iterations','white','clipped_norm'):
            self.assertEqual(before[k],after[k])
        self.assertAlmostEqual((after['clipped']-before['clipped'])/after['clipped_norm'],400.,places=7)
        self.assertIsNone(wb.window(t[t>0],y[t>0],0.,.01,.35,1.25))

    def test_omitted_sector_and_sign(self):
        from .wide_bias import combine
        def result(sign,sectors):
            def visit(y,s):
                row=dict(sign=sign,status='measured',sector=str(s),high=0,low=1,maximum=13.,minimum=-378.)
                for h in ('clipped','plain'):
                    row[h+'_ppm']=sign*y
                    row[h+'_error']=1.
                return row
            return combine([visit(y,s) for y,s in zip([4.,3.,1.],sectors,strict=True)])
        for sign in (-1,1):
            self.assertFalse(result(sign,[1,1,2])['persistent'])
            b=result(sign,[1,2,3])
            self.assertTrue(b['persistent'])
            self.assertEqual(b['clipped_positive'],3)
            self.assertAlmostEqual(b['clipped_ppm'],sign*8/3.)
            self.assertAlmostEqual(b['clipped_away'],4/np.sqrt(2))

    def test_moving_object_scope(self):
        from .wide_motion import selected
        p={h+k:str(x) for h in ('','local_') for k,x in
           [('measured',5),('positive',3),('z',3.),('away',2.),('drop1',2.)]}
        self.assertEqual(selected(p,2.,2,-31.),'repeat')
        self.assertEqual(selected(p,4.,3,-30.),'repeat strong')
        self.assertFalse(selected(p,5.,3,31.))
        self.assertEqual(selected(dict(p,local_away='1.99'),4.,1,31.),'strong')
        self.assertFalse(selected(dict(p,local_away=''),3.9,1,31.))
        self.assertEqual(selected(dict(p,measured='1'),3.,1,89.),'single')

    def test_supported_clocks_and_comparisons(self):
        from . import wide_findings as wf
        a=dict(orbit_constraint='fixed_clock',orbit_timing_checked='True',orbit_fixed_delta='2.',
               orbit_central_delta='5.',orbit_central_width='.2',orbit_central_mass='.58',
               orbit_central_wd_ppm='700.',orbit_central_point_ppm='920.',projection_ppm='600.',
               sign='1',duration_days='.21',kind='repeat',loc_z='4.1',loc_edge='False',
               loc_radius='.2',loc_fit_r90='.4',projection_local_near_pc4_lower_snr='1.3',
               projection_local_far_pc4_lower_snr='1.6',reference='False',new_source='True',
               selection='pass strong',methods='repeat pair',no_astro_two_body='False')
        for name in ('projection','projection_local','deblended'):
            for k,x in [('measured',5),('positive',4),('z',4.),('away',2.25),('drop1',3.)]:
                a[name+'_'+k]=str(x)
        self.assertEqual(wf.subsets(a),{'all','pass','strong','new','pair','physical'})
        self.assertEqual(wf.subsets(dict(a,reference='True')),{'reference'})
        for bias,loss,survival in [('False','0',False),('True','0',True),('True','1',False)]:
            q=dict(a,bias_persistent=bias,moving_attenuated=loss)
            wf.flags(q)
            self.assertEqual(q['survives'],survival)
            self.assertFalse(q['single_image'])
            self.assertTrue(q['wd'])
            self.assertFalse(q['point'])
        s=dict(a,kind='single',bias_clipped_z='3.1',projection_measured='1',orbit_constraint='epoch')
        wf.flags(s)
        self.assertTrue(s['single_timed'])
        self.assertFalse(s['survives'])


if __name__=='__main__':
    unittest.main()

"""Checks on pulse withholding and inclusion of nearby minor bodies."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.common.pulse_search import fit_pulse,template
from .catalog import write
from .extension_tracks import hits
from .repeat_variability import filter_model, combine
from .variability import MODES


class VariabilityTests(unittest.TestCase):
    def test_held_out_windows_do_not_train_the_fit(self):
        t=np.arange(.001,26.,.004)
        p,c,w=4.742247,2.35,.04
        y=.03*np.sin(2*np.pi*t/.4724)
        y+=np.random.default_rng(418576).normal(0.,.0004,len(t))
        signal=.0015*sum(template(t,c+j*p,w) for j in range(6))
        ok,ref,m1=filter_model(t,y,.004,c,p,w)
        other,trace,m2=filter_model(t,y+signal,.004,c,p,w)
        np.testing.assert_array_equal(ok,other)
        self.assertTrue(np.array_equal(trace['frequencies'],ref['frequencies']))
        self.assertAlmostEqual(1./trace['frequencies'][0],.4724,places=3)
        for n in MODES:
            np.testing.assert_allclose(m1[n],m2[n],rtol=0.,atol=1.e-12)
        fit=fit_pulse(t,y+signal-m2[4],c,w,bin_days=.004)
        empty=fit_pulse(t,y-m1[4],c,w,bin_days=.004)
        self.assertAlmostEqual(fit['amplitude_ppm']-empty['amplitude_ppm'],1500.,places=5)

    def test_no_inference_for_short_series(self):
        t=np.arange(0.,4.,.005)
        self.assertIsNone(filter_model(t,1.+t,.005,.3,3.,.08))

    def test_exclusion(self):
        t=np.arange(.01,18.,.01)
        y=np.cos(t)+np.random.default_rng(2).normal(0,.04,len(t))
        use,info,_=filter_model(t,y,.01,1.,7.,.1,avoid=8.)
        self.assertGreater(info['excluded'],60)
        self.assertGreater(min(abs(t[use]-8.)),.35)

    def test_weights_and_missing_visits(self):
        base={k:'0' for k in ('source_id','tic_id','event_id','sample','new_source',
                              'no_nss_solution','kind','priority','period_days','fit_duration_days','fit_snr')}
        def visit(i):
            q=dict(cycle=i,sector=i,first_frequency=.48,raw=2.,error=float(i),status='measured')
            for n in MODES:
                q[str(n)+'_ppm']=2.*i
                q[str(n)+'_error']=1000.
            return q
        result=combine(base,[visit(1),visit(2),dict(cycle=3,status='too short')])
        self.assertEqual((result['measured'],result['total']),(2,3))
        self.assertAlmostEqual(result['raw_ppm'],2.)
        self.assertAlmostEqual(result['4_ppm'],2.4)
        self.assertAlmostEqual(result['4_err'],1/np.sqrt(1.25))


class NearbyObjectTests(unittest.TestCase):
    def test_center_and_window_union(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)
            entries=[dict(sample_test='low',event_id='one',query_sha256='x',number=i,
                     center_hit=bool(i%2),window_hit=bool(i//2)) for i in range(4)]
            write(path/'moving_objects.csv.gz',entries)
            result=hits(path)
            self.assertEqual(list(result),[('low','one','x')])
            self.assertEqual([int(q['number']) for q in next(iter(result.values()))],[1,2,3])
            write(path/'moving_objects.csv.gz',[])
            self.assertFalse(hits(path))


if __name__=='__main__':
    unittest.main()

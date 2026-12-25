"""Clock identity, side contrasts and nonexclusive review filters."""
import unittest

from . import follow_review as r


def data(**kwargs):
    q=dict(stage='direct',sign='1',source_id='7155246512998719232',period_days='79.1234',
           center_btjd='1432.1',duration_days='.301',available='2',snr='4.0',mask_pc4_snr='3',
           near_pc4_lower_snr='2',far_pc4_lower_snr='2',drop1='2',mask_pc4_other='2.5',
           control_tic='',new_source='True',no_astro_two_body='True',no_nss_solution='True',
           status='measured',constraint='fixed_clock',timing_checked='True',nested='True',
           fixed_ordered='True',free_converged='True',fixed_converged='True',
           fixed_delta='9',central_converged='True',central_delta='10')
    q.update(kwargs)
    q['support']=r.level(q)
    q['comparable']=r.good(q)
    return q


def summary(rows):
    a,=[q for q in r.sensitivity(rows) if q['sign']=='1' and q['stage']=='all'
        and q['sample']=='all' and q['min_z']==2. and q['max_delta']==9.]
    return a


class ClockTests(unittest.TestCase):
    def test_exact_ephemeris(self):
        d=data()
        self.assertEqual(r.exact(d),r.exact(data(stage='stack',center_btjd='1432.10')))
        for key,val in [('source_id','7155246512998719233'),('center_btjd','1432.11'),
                        ('period_days','79.123400001'),('duration_days','.300'),('sign','-1')]:
            self.assertNotEqual(r.exact(d),r.exact(data(**{key:val})))

    def test_side(self):
        self.assertEqual(r.criterion(data(),2.),(True,True,True))
        for v in ('','0','1.9999',-1):
            self.assertEqual(r.criterion(data(far_pc4_lower_snr=v),2.),(True,True,False))
        self.assertEqual(r.criterion(data(drop1=''),2.),(True,False,False))
        self.assertEqual(r.criterion(data(mask_pc4_snr='2.99'),2.),(False,False,False))
        self.assertEqual(r.criterion(data(available='1'),2.),(False,False,False))

    def test_usable_clock(self):
        self.assertTrue(r.good(data()))
        for k,v in [('constraint','fixed_epoch'),('free_converged','False'),
                    ('nested',''),('status','no astrometric product')]:
            self.assertFalse(r.good(data(**{k:v})))

    def test_rows_and_unique(self):
        q=summary([data(),data(stage='stack'),data(sign='-1'),data(center_btjd='1100',fixed_delta='10'),
                   data(source_id='1100',near_pc4_lower_snr='1.0')])
        self.assertEqual((q['total_tests'],q['total_clocks'],q['total_stars']),(4,3,2))
        self.assertEqual(q['repeat_clock_stars'],2)
        self.assertEqual((q['sides_clocks'],q['clock_clocks'],q['central_clocks']),(2,1,0))

    def test_require_same_ephemeris(self):
        q=summary([data(near_pc4_lower_snr='1.5'),data(fixed_delta='12',period_days='79.123')])
        self.assertEqual((q['repeat_clock_stars'],q['sides_stars'],q['clock_stars']),(1,1,0))

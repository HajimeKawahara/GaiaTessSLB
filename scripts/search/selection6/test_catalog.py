"""Tests of the catalog join, secondary timing and survey reporting conventions."""
from collections import Counter
import csv
import gzip
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from . import OUT, CAT, CONTROL, load
from .catalog import source,summary,groups,write
from .opposition import opposite,join,common,summaries,ASTEROID
from .triage import repeat,rv_summary,image_summary,assemble


class JoinTests(unittest.TestCase):
    def test_consistent_width(self):
        event=dict(shared=True,strong_repeat=True,cycles=5,positive=2,snr=2.,other_snr=1.,
                   ppm=200.,err=100.,sap_snr=1.,chi2dof=1.,point_joint_scale=1,
                   pred_cycles=4,pred_positive=4,pred_snr=6.,pred_other_snr=5.,
                   pred_ppm=120.,pred_err=20.,pred_sap_snr=4.,pred_chi2dof=1.,
                   pred_point_joint_scale=2,duration_days=.2,expected_duration_days=.1)
        flags=dict(folded_dip_ppm=200.,nearby_dip_ppm=200.,deepest_ppm=700.,two_or_more=True,
                   alternate_repeat=False,side_pass=False,focus=False,negative_flag=False)
        cameras=dict(comparison_epochs=4,common_events=0)
        r,chosen,_=repeat(event,flags,cameras)
        self.assertTrue(chosen)
        self.assertEqual((r['raw_ppm'],r['raw_error'],r['raw_snr']),(200.,100.,2.))
        self.assertEqual((r['fit_ppm'],r['fit_err'],r['fit_snr']),(120.,20.,6.))
        self.assertEqual((r['fit_duration_days'],r['fit_positive'],r['fit_cycles']),(.1,4,4))
        for what in ('dip','common'):
            stronger=flags|dict(negative_flag=what=='dip')
            check=cameras|dict(common_events=2 if what=='common' else 0)
            _,chosen,queue=repeat(event,stronger,check)
            self.assertFalse(chosen)
            self.assertTrue(queue)

    def test_incomplete_diagnostics(self):
        self.assertFalse(image_summary(None)['image_support'])
        self.assertFalse(image_summary({'image_status':'invalid_norm'})['image_support'])
        self.assertFalse(rv_summary(None)['rv_tension'])
        q=dict(n=9,delta_chi2=200.,free_chi2dof=1.,free=dict(theta=[11.,15.],
                  max_offset=.5,mass_function_msun=.01),success=True,outside_period_window=False)
        r=dict(outcome='measured',fit=dict(valid=q,status_zero=q))
        self.assertTrue(rv_summary(r)['rv_tension'])
        r['fit']['status_zero']=q|dict(delta_chi2=2.)
        self.assertFalse(rv_summary(r)['rv_tension'])
        r['fit']['valid']=q|dict(outside_period_window=True)
        r['fit']['status_zero']=dict(n=8)
        self.assertFalse(rv_summary(r)['rv_tension'])

    def test_trial_keys_round_trip(self):
        rows=[dict(source_id=str(i),event_id=str(i)+'_periodic',note='a, b') for i in CONTROL]
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/'events.csv.gz'
            write(p,rows)
            first=p.read_bytes()
            with gzip.open(p,'rt') as stream:
                self.assertEqual(list(csv.DictReader(stream)),rows)
            write(p,rows)
            self.assertEqual(first,p.read_bytes())

    @unittest.skipUnless((CAT/'targets.csv').exists(),'Local Selection 6 cache required')
    def test_real_source_join(self):
        sources=set(map(str,CONTROL))
        groups_count=Counter()
        seen=set()
        for t,events in assemble(False,sources):
            seen.add(t['source_id'])
            a=source(t,events,True)
            self.assertEqual(a['tic_id'],CONTROL[int(t['source_id'])])
            self.assertEqual(a['requested'],a['searched']+a['unavailable'])
            self.assertGreater(a['s5_compatible'],0)
            self.assertTrue(all(x['priority']=='reference' for x in events))
            z=summary(a,events)
            self.assertGreater(z['searched_sources'],0)
            groups_count.update(groups(t))
        self.assertEqual(seen,sources)
        self.assertEqual(groups_count['controls'],4)
        self.assertEqual(groups_count['previous_photometry'],4)


class PairedTests(unittest.TestCase):
    def test_opposite_must_be_same_draw(self):
        z={'branch':np.array([0,0,1,1]),'period':np.array([10.,12.,10.,12.]),
           'duration':np.full(4,.2),'t0':np.array([1.,1.,6.,7.]),
           'impact':np.zeros(4),'detached':np.ones(4,bool),'usable':np.ones(4,bool),
           'amplitude_point':np.full(4,.001)}
        ii=opposite(z)
        np.testing.assert_array_equal(ii,[2,3,0,1])
        stats=dict(ppm=900,err=100)
        visits=[dict(center_btjd=c,duration_days=.2) for c in (1.,11.,21.)]
        timing,shape,point=common(z,visits,stats)
        for a in (timing,shape,point):
            np.testing.assert_array_equal(a,[True,False,False,False])
        a=dict(n=3,z=6.,after_positive=4.,after_negative=-4.,positive=3,negative=0,ppm=900.,err=150.)
        b=dict(n=3,z=-7.,after_positive=-5.,after_negative=4.,positive=0,negative=3,ppm=-700.,err=100.)
        q,_=join({0:a},{3:b},ii,z,point)
        self.assertEqual(q['rear_dip_supported'],0)
        q,_=join({0:a},{2:b},ii,z,point)
        self.assertEqual(q['rear_dip_supported'],1)
        self.assertEqual(q['rear_bump_supported'],0)
        self.assertAlmostEqual(q['rear_dip_rear_phase'],.5)
        q,_=join({0:a},{2:b|dict(after_negative=1.)},ii,z,point)
        self.assertEqual(q['rear_dip_supported'],0)

    def test_remove_one_visit_and_duplicate(self):
        rows=[dict(cycle=i,sector=s,center_btjd=t,duration_days=.15,amplitude_ppm=1200.,error_ppm=300.)
              for i,(s,t) in enumerate([(45,2550.9),(46,2561.26),(46,2571.56),(71,3240.98)])]
        rows.append(rows[-1]|dict(sector=72,error_ppm=400.))
        visits,kept,stats=summaries(rows,'63082902',2561.2739)
        self.assertEqual(len(visits),4)
        self.assertEqual([x['sector'] for x in kept],[45,46,71])
        self.assertEqual(stats['omit_s46_cycles'],2)
        self.assertAlmostEqual(stats['snr'],4.*np.sqrt(3.))
        self.assertEqual(summaries(rows,'other',2561.2739)[2]['removed'],0)

    @unittest.skipUnless((OUT/'screen/targets').exists(),'Local Selection 6 cache required')
    def test_asteroid_time(self):
        f=OUT/'screen/targets/668547707285277440.json'
        t=next(r for r in load(f)['detail'] if r['key'].endswith('_periodic'))
        for k,n in (('measured',7),('expected',8)):
            rows=t[k]['fits']
            _,kept,stats=summaries(rows,'63082902',load(ASTEROID)['center_btjd'])
            self.assertEqual(len(kept),n)
            self.assertEqual(stats['positive'],n)
            self.assertGreater(stats['other_snr'],4.5)


if __name__=='__main__':
    unittest.main()

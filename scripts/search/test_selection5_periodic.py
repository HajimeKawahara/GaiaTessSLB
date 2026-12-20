"""Independent checks of the saved periodic review, including both durations."""
from collections import Counter, defaultdict
from math import isclose, sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts.search.selection5_periodic import (
    CAT, DEST, OUT, REC, ROOT, WORK, assess, get, orbit, read, sha, summary,
)


class PeriodicReview(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record=get(REC/'selection5_periodic_review.json')
        cls.primary=read(DEST/'all.csv')
        cls.other=read(DEST/'alternatives.csv')
        cls.all=cls.primary+cls.other

    def test_inventory_and_prior_decisions(self):
        self.assertEqual(len(self.primary),684)
        self.assertEqual(len(self.other),5)
        self.assertEqual(len({r['orbit_key'] for r in self.all}),689)
        self.assertEqual(len({r['event_id'] for r in self.all}),684)
        self.assertEqual(len({r['review_id'] for r in self.all}),689)
        self.assertEqual({r['source_id'] for r in self.primary},
                         {r['source_id'] for r in read(CAT/'coverage.csv') if int(r['periodic'])})
        self.assertEqual({r['event_id']:r['disposition'] for r in read(CAT/'periodic.csv')},
                         {r['event_id']:r['disposition'] for r in self.primary if r['previous']})
        self.assertEqual({r['orbit_key']:r['disposition'] for r in read(CAT/'alternate_orbits.csv')
                          if r['kind']=='periodic'},
                         {r['orbit_key']:r['disposition'] for r in self.other if r['previous']})
        self.assertEqual({r['tic_id'] for r in self.primary if r['disposition']=='SLC'},
                         {'52869343','63082902'})
        for p,h in self.record['parents'].items():
            self.assertEqual(sha(REC.parent/p),h)
        for p,h in self.record['outputs'].items():
            self.assertEqual(sha(DEST/p),h)
        for p,h in get(REC/'pulse_catalog.json')['ledgers'].items():
            self.assertEqual(sha(CAT/p),h)

    @unittest.skipUnless((OUT/'screen/triggers.csv').is_file(),'needs the search workspace')
    def test_source_checkpoints(self):
        for items,name in [(self.primary,'screen'),(self.other,'alternatives')]:
            source=[r for r in read(OUT/name/'triggers.csv') if r['kind']=='periodic']
            self.assertEqual(Counter((r['event_id'],r.get('orbit_key') or r['source_id']) for r in source),
                             Counter((r['event_id'],r['orbit_key']) for r in items))
        self.assertFalse(any(r['kind']=='periodic' for r in read(OUT/'late/triggers.csv')))
        for p,h in self.record['inputs'].items():
            self.assertEqual(sha(ROOT/p),h,p)
        for inputs in get(WORK/'inputs.json').values():
            for p,h in inputs.items():
                self.assertEqual(sha(ROOT/p),h,p)

    def test_cycle_statistics(self):
        groups=defaultdict(list)
        index={r['review_id']:r for r in self.all}
        for a in read(DEST/'cycles.csv'):
            parent=index[a['review_id']]
            self.assertEqual((a['tic_id'],a['orbit_key']),(parent['tic_id'],parent['orbit_key']))
            self.assertIn(a['width'],('search','predicted'))
            groups[a['review_id'],a['width']].append(a)
        self.assertEqual(sum(map(len,groups.values())),26258)
        for key,r in index.items():
            for width,prefix in [('search','raw_'),('predicted','expected_fit_')]:
                rows=groups[key,width]
                self.assertEqual(len(rows),int(r[prefix+'n']))
                self.assertEqual(len({v['cycle'] for v in rows}),int(r[prefix+'cycles']))
                if not rows:
                    self.assertFalse(r[prefix+'snr'])
                    continue
                best=max(rows,key=lambda v:float(v['amplitude_ppm'])/float(v['error_ppm']))['cycle']
                self.assertTrue(all((v['omitted']=='True')==(v['cycle']==best) for v in rows))
                for stat,part in [('snr',rows),('other_snr',[v for v in rows if v['cycle']!=best])]:
                    if not part:
                        self.assertFalse(r[prefix+stat])
                        continue
                    score=sum(float(v['amplitude_ppm'])/float(v['error_ppm'])**2 for v in part)
                    score/=sqrt(sum(float(v['error_ppm'])**-2 for v in part))
                    self.assertTrue(isclose(score,float(r[prefix+stat]),abs_tol=1e-9),key)

    def test_dispositions_and_velocities(self):
        extra=[r for r in self.primary if not r['previous']]
        self.assertEqual(len(extra),672)
        for k,total in [('screen','primary_screen'),('predicted_screen','predicted_screen')]:
            self.assertEqual(Counter(r[k] for r in extra),self.record[total])
            self.assertFalse(any(r[k]=='compatible' for r in extra))
        self.assertEqual(sum(r['screen']=='scale' and r['height_joint']=='0' for r in extra),12)
        self.assertEqual(Counter(r['screen'] for r in extra if r['repeat']=='True'),
                         dict(timing=17,geometry=3,scale=1))
        self.assertTrue(all(r['rv_delta'] for r in extra if r['repeat']=='True'))
        self.assertEqual(sum(bool(r['rv_n']) for r in extra),39)
        self.assertEqual(sum(int(r['rv_n'] or 0) for r in extra),1242)
        self.assertTrue(all(float(r['rv_delta'])>=-.002 and r['rv_converged']=='True'
                            for r in extra if r['rv_delta']))
        self.assertTrue(all(r['visual'] and r['evidence'] for r in self.all if not r['previous']))

    def test_drop_whole_cycle_and_thresholds(self):
        rows=[dict(cycle=c,amplitude_ppm=h,error_ppm=1.,sector=i)
              for i,(c,h) in enumerate([(2,5),(2,2),(3,3)])]
        self.assertAlmostEqual(summary(rows)['other_snr'],3.)
        self.assertEqual(assess({'raw_cycles':0}),'coverage')
        r=dict(raw_cycles=3,raw_snr=4.,raw_other_snr=3.,geometry_joint=1,point_joint_scale=1)
        self.assertEqual(assess(r),'compatible')
        self.assertEqual(assess(dict(r,raw_other_snr=2.999)),'dominant')

    def test_one_orbit_must_match_every_epoch(self):
        with TemporaryDirectory() as d:
            p=Path(d)/'example.npz'
            np.savez(p,period=[10.,10.],t0=[0.,1.],duration=[.1,.1],impact=[.1,.1],
                     amplitude_point=[.001,.001],detached=[True,True],usable=[True,True])
            def matches(times):
                return orbit(p,dict(duration_days=.1),times,dict(n=len(times),ppm=500,err=100))
            self.assertEqual(matches([0.,11.])['geometry_joint'],0)
            self.assertEqual(matches([0.,10.])['point_joint_scale'],1)
            self.assertNotIn('point_joint_scale',matches([]))


if __name__=='__main__':
    unittest.main()

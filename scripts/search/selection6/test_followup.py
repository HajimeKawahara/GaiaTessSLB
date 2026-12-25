"""Synthetic recovery checks and read-only regressions on four archived controls."""
import unittest
import numpy as np

from . import OUT,CONTROL,CAT,load,sha
from .injections import integrate,selection,wrap
from .phase_control import grids,find
from .recurrence import compatible,other_centers
from .roster import BATCHES,records
from .rv import epoch_fit,fore,rv
from .stack import pool
from .survey import periodic
from .windows import cadence_stats,contrast,observations,score
from scripts.common.pulse_search import robust_sigma
from scripts.pixels.tic52869343 import pulse


class PositiveAndNegative(unittest.TestCase):
    def test_exposure_integral(self):
        for dt in (1/48,1/144,1/720):
            t=np.arange(-.5,.5,dt)
            for w in (.081,.25,.48):
                exact=pulse(t-.0007,w,dt)
                h=integrate(t-.0007,w,dt)
                self.assertLess(np.max(abs(exact-h)),.05)
                self.assertAlmostEqual(np.sum(exact)*dt,w*(.4+.6*np.pi/4),places=12)
                self.assertLess(abs(np.sum(h-exact)*dt),.0025)

    def test_full_grid(self):
        p,err,w,dt=12.0,.08,.12,1./96
        t=np.r_[np.arange(0,23,dt),np.arange(950,975,dt)]
        actual=p-2.7*err
        c=5.33
        f=np.random.default_rng(493).normal(0.,.00025,len(t))
        y=f+.005*integrate(wrap(t-c,actual),w,dt)
        best=periodic(t,y,p,err,w,dt)
        self.assertTrue(best['initial_grid_capped'])
        self.assertFalse(best['period_grid_capped'])
        blocks=grids(p,err,w,dt,np.ptp(t))
        self.assertGreater(len(blocks),1)
        pg=np.unique(np.concatenate([a for a,_ in blocks[1:]]))
        self.assertAlmostEqual(pg[0],p-3*err,places=11)
        self.assertAlmostEqual(pg[-1],p+3*err,places=11)
        self.assertLess(max(np.diff(pg))*np.ptp(t)/pg[-1],.26*w)
        noise=robust_sigma(np.diff(y))/np.sqrt(2)
        positive=find(t,y,noise,blocks)
        negative=find(t,-y,noise,blocks,-1)
        self.assertEqual(positive,negative)
        self.assertAlmostEqual(positive['period'],best['period_days'],places=9)
        self.assertAlmostEqual(positive['score'],best['formal_depth_snr'],places=9)
        self.assertLess(abs(positive['period']-actual)*np.ptp(t)/actual,.5*w)
        self.assertGreater(positive['score'],30)

    def test_window_has_zero_linear_response_and_checks_coverage(self):
        t=np.arange(2110,2130,1./48)
        c,w=np.array([2113.,2117.,2121.]),np.array([.4,.55,.36])
        data=cadence_stats(t,1.3+.07*(t-2120),1/48)
        # Exact linear data have zero formal noise, so supply a nonzero scale.
        ix,diff,err=contrast((*data[:-1],.001),c,w)
        np.testing.assert_array_equal(ix,np.arange(3))
        np.testing.assert_allclose(diff,0.,atol=1.e-12)
        self.assertTrue((err>0).all())
        good=abs(t-2117.)>.36
        g=cadence_stats(t[good],np.ones(good.sum()),1/48)
        np.testing.assert_array_equal(contrast((*g[:-1],.001),c,w)[0],[0,2])

    @unittest.skipUnless((OUT / 'local_snr.so').is_file(), 'build the optional native scanner')
    def test_visits_one_per_cycle_and_sign(self):
        z=dict(usable=np.array([True,False]),duration=np.array([.36,.36]),
               period=np.array([16.,16.]),t0=np.array([5.,5.]),impact=np.zeros(2),
               detached=np.ones(2,bool),branch=np.array([0,1]),amplitude=np.full(2,.003))
        epochs=[]
        rng=np.random.default_rng(4239)
        for j in range(4):
            t=np.arange(j*16,j*16+11,1/48)
            f=integrate(t-5-j*16,.36,1/48)*.003+rng.normal(0.,.0002,len(t))
            epochs.append((dict(sector=j,search_bin_days=1/48,duration_scales=[
                dict(duration_days=.36,score_scale=1.)]),dict(time=t,flux=f,search_flux=f)))
        for sign in (-1,1):
            s=[(a,dict(b,flux=sign*b['flux'],search_flux=sign*b['flux'])) for a,b in epochs]
            hit=observations(z,s+[s[0]])
            self.assertEqual(len(hit[0]),4)
            stats,peaks=score(z,hit)
            name='pos' if sign==1 else 'neg'
            self.assertEqual(stats['observable_draws'],1)
            self.assertTrue(stats[name+'_pass'])
            self.assertEqual(peaks[name]['cycles'],list(range(4)))
            main=pool(z,s,.36)
            mark='positive_geometry' if sign==1 else 'negative_geometry'
            self.assertGreater(main[mark]['strength'],1)
        other=other_centers(epochs,21.,.36,np.array([16.]))
        self.assertEqual([u[1] for u in other],[-1,1,2])
        self.assertTrue(all(u[2]>0 for u in other))

    def test_same_draw(self):
        e=dict(center_btjd=5.,duration_days=.3,raw_ppm=3000.,raw_snr=10.,primary_scale='FLAME')
        z=dict(period=np.full(4,50.),duration=np.array([.35,.1,.35,.35]),
               t0=np.array([5.,5.,8.,5.]),impact=np.zeros(4),detached=np.ones(4,bool),
               usable=np.ones(4,bool),amplitude_point=np.array([.0002,.005,.005,.0025]),
               amplitude=np.full(4,.002),m2=np.arange(1.,5.))
        r,mask=compatible(z,e)
        self.assertEqual(r['geometry_contact'],3)
        self.assertEqual(r['duration_contact'],2)
        self.assertEqual(r['compact_compatible'],1)
        np.testing.assert_array_equal(np.flatnonzero(mask),[3])
        _,mask=compatible(z,dict(e,primary_scale='solar_filter_only'))
        self.assertFalse(mask.any())

    def test_foreground_sign(self):
        p,k,e,omega,tp,gamma=39.3,38.,.22,.83,2004.,20.
        t=np.sort(np.random.default_rng(342).uniform(1400.,2800.,60))
        y=rv((p,k,e,omega,tp,gamma),t)
        data=t,y,np.full(len(t),.5)
        starts=[dict(p=p,dp=.018,K=k,e=e,omega=omega+j*np.pi,tp=tp) for j in (0,1)]
        for idx in (0,1):
            c=tp+fore(p,e,omega+idx*np.pi)+np.arange(0,26,5)*p
            q=epoch_fit(data,starts,c,p,.24)
            self.assertLess(q['free']['chi2'],1.e-6)
            if idx:
                self.assertGreater(q['delta_chi2'],5000.)
            else:
                self.assertLess(abs(q['delta_chi2']),1.e-6)
        self.assertEqual(epoch_fit([x[:8] for x in data],starts,c,p,.24),dict(n=8))


@unittest.skipUnless((CAT / 'targets.csv').is_file() and (OUT / 'screen/targets').is_dir(),
                     'Local Selection 6 archive required')
class LocalArchive(unittest.TestCase):
    def test_distinct_sources(self):
        rows=list(records(CAT/'targets.csv'))
        self.assertEqual(len(rows),len(set(r['source_id'] for r in rows)))
        self.assertEqual(len(rows),sum(load(d/'selection.json')['targets'] for d in BATCHES.values()))
        self.assertFalse(any(r['no_nss_solution']=='True' and r['prior']!='0' for r in rows))
        self.assertEqual(sum(r['no_nss_solution']=='True' for r in rows),6644)
        self.assertEqual(sum(r['new_source']=='True' for r in rows),41744)
        self.assertTrue(all(str(int(r['source_id']))==r['source_id'] for r in rows))
        outside=load(OUT/'bh_outside_fits/results.json')
        self.assertEqual(len(outside),4)
        self.assertFalse(set(outside)&set(r['source_id'] for r in rows))
        self.assertEqual(sum(bool(r['bh_table_name']) for r in rows),41)

    def test_fixed_recovery_on_real_controls(self):
        for sid,tic in CONTROL.items():
            path=OUT/'targets'/f'{sid}.json'
            screen=load(OUT/'screen/targets'/path.name)
            self.assertEqual(screen['signature'],sha(path))
            self.assertEqual(screen['coverage']['tic_id'],tic)
            kind='stack' if tic=='272090787' else 'periodic'
            found=[e for e in screen['events'] if e['kind']==kind and e['shared']]
            self.assertTrue(found)
            r=max(found,key=lambda e:e['snr'])
            self.assertGreater(r['other_snr'],4)
            self.assertGreaterEqual(r['point_joint_scale'],1)
            evidence=load(OUT/'velocity/events'/(r['event_id']+'.json'))
            self.assertLess(evidence['fit']['valid']['delta_chi2'],1)

    def test_injection_cohort(self):
        rows=selection(120)
        self.assertEqual(len(rows),2435)
        self.assertEqual(len(rows),len({r['source_id'] for r in rows}))
        self.assertFalse(any(int(r['source_id']) in CONTROL for r in rows))


if __name__=='__main__':
    unittest.main()

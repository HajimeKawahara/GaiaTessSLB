"""Read-only replay of the TIC 274625582 pixel contrasts and release checks."""
from collections import Counter
import csv
import hashlib
import json
import numpy as np

from measure import ROOT, CAT, META, T0, PERIOD, inputs, load_curve, measure, fit, design


def rows(name):
    with (CAT / (name+'.csv')).open() as f:
        return list(csv.DictReader(f))


def verify():
    record = json.loads((ROOT/'mceg/evidence/20261225/tic274625582_eclipses.json').read_text())
    for k in ('parents','files'):
        for path,digest in record[k].items():
            assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==digest,path
    assert record['tic_id']==META['tic_id']=='274625582'
    assert record['classification']=='SLC'
    assert record['physical_identification']=='incomplete'
    d=inputs()
    assert len(d['sectors'])==17
    assert sum(len(d[f's{s}_time']) for s in d['sectors'])==19008
    assert sum(int(d[f's{s}_count'].sum()) for s in d['sectors'])==89457
    catalog={r['model_id']:r for r in csv.DictReader(
        (CAT.parent/'selection6/lead_orbits.csv').read_text().splitlines())}
    assert META['pulse']==catalog['valid.dense.chord']
    rear=d['rear'][48]
    assert abs((rear[5]-T0)/PERIOD-rear[2])<1e-9
    data=rows('visits')
    checks={(int(r['sector']),r['event']):r for r in data if r['product']=='PRF4'}
    seen=set()
    for s in d['sectors']:
        curve=load_curve(d,s,'PRF4')
        for v in measure(curve,rear):
            key=(s,v.row['event'])
            assert key not in seen
            seen.add(key)
            for field in ('ppm','error','btjd','z'):
                assert np.isclose(v.row[field],float(checks[key][field]),rtol=1e-6)
            # A neighboring step and an independent slope must not leak
            # into the fitted amplitude when the model is correctly specified.
            m=v.model
            beta=np.zeros(m.X.shape[1])
            beta[:m.W.shape[0]]=[310.,-200.] if m.W.shape[0]==2 else [-200.]
            beta[-2:]=[100.,-50.]
            np.testing.assert_allclose(m.W@(m.X@beta),beta[:len(m.W)],atol=1e-7)
            blocked=curve.ok.copy()
            curve.ok[m.ii[m.signals[:,v.i]>0]]=False
            center=rear[5] if key[1]=='rear' else T0
            assert fit(curve,center+v.row['cycle']*PERIOD,
                       design(v.row['cycle'],rear)[int(key[1]=='rear')]) is None
            curve.ok=blocked
    assert seen==set(checks) and len(seen)==24
    assert Counter(k[1] for k in seen)=={'pulse':9,'early':9,'rear':6}
    for summary in rows('contrasts'):
        selected=[r for r in data if all(r[k]==summary[k] for k in ('product','event'))]
        assert len(selected)==len({r['cycle'] for r in selected})==int(summary['n'])
        for omit in (False,True):
            subset=[r for r in selected if not omit or r['sector']!=summary['drop_sector']]
            if omit and not summary['drop_sector']:
                continue
            w=np.array([1/float(r['error'])**2 for r in subset])
            val=np.average([float(r['ppm']) for r in subset],weights=w)
            prefix='drop_' if omit else ''
            assert abs(val-float(summary[prefix+'ppm']))<1e-6
            assert abs(w.sum()**-.5-float(summary[prefix+'error']))<1e-6
    for event,expected in record['results'].items():
        point=next(r for r in rows('locations') if r['event']==event and r['member']=='0')
        center=next(r for r in rows('maps') if r['event']==event and r['east_arcsec']==r['north_arcsec']=='0')
        assert np.isclose(float(center['ppm']),float(point['isolated_ppm']))
        assert np.isclose(float(center['score']),expected['z'])
    profile=[r for r in rows('rear_profile') if r['product']=='PRF4']
    assert len(profile)==73 and all(float(r['delta_chi2'])<=9 for r in profile)
    assert abs(min(float(r['z']) for r in profile)+1.303)<.001
    assert abs(float(rows('injection')[0]['median'])+200)<1
    scan=rows('phase_scan')
    for best in rows('phase_tests'):
        tests=[r for r in scan if r['product']=='PRF4' and r['width_h']==best['width_h']]
        assert len(tests)==1956
        assert min(tests,key=lambda r:float(r['z']))['phase']==best['phase']
    peers=rows('detector_peers')
    assert len({r['other'] for r in peers})==49
    assert all(float(r['arcsec'])>=300. for r in peers)
    assert len({(r['other'],r['sector']) for r in peers})==268
    print(f"Verified {len(record['files'])} files, 17 sectors and 24 pixel contrasts.")
    print('Joint contrasts, gaps, scan, field comparisons and fixed-template injection passed.')


if __name__=='__main__':
    verify()

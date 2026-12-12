"""Compare the Sector 105 event at fixed times across the monitored cameras."""
import numpy as np
from targets import R, ROOT, S, INPUT, read, selection12
import json

TIME = 4231.42


def contrast(t, y):
    valid = np.isfinite(y)
    peak = (abs(t)<=1.5) & valid
    side = (abs(t)>=3) & (abs(t)<=6) & valid
    if min(peak.sum(), (side & (t<0)).sum(), (side & (t>0)).sum())<3:
        return np.nan
    return np.mean(y[peak]-np.polyval(np.polyfit(t[side],y[side],1),t[peak]))


def study():
    channels = selection12()
    group = {x['tic_id']:x for x in read(INPUT) if x['sector']=='105' and x['pattern']=='COMMON'}
    series = [r for r in read(R/'selection12_single_review_20261212/sectors.csv') if r['sector']=='105']
    for t,x in group.items():
        if x['selection']=='3':
            row = json.loads((S/'sectors'/f"{x['gaia_dr4_source_id']}_s0105.json").read_text())['sector']
            series.append(dict(row,camera=x['camera'],ccd=x['ccd'],selection=3))
    assert len({r['tic_id'] for r in series})==len(series)
    data, comparisons = {}, []
    for r in series:
        tic = r['tic_id']
        with np.load(ROOT/'data/processed'/(r['label']+'.npz')) as z:
            t = 24*(z['time']-TIME)
            y, raw, sky = z['flux']*1e6,z['sap']*1e6,z['background']
            if tic in group:
                near = abs(t)<12
                data['s'+tic] = np.array([t[near],y[near],raw[near],sky[near]])
            row = dict(tic_id=tic,camera=int(r['camera']),ccd=int(r['ccd']),selection=3 if r['selection']==3 else channels[r['source_id']],
                       product=r['provenance'],member=tic in group)
            for name, z0 in [('prepared',y),('aperture',raw),('background',sky)]:
                for hours in [0,12,24]:
                    v = contrast(t+hours,z0)
                    row[name+'_'+str(hours)+'h'] = round(float(v),4) if np.isfinite(v) else None
            comparisons.append(row)
    return data, comparisons


if __name__=='__main__':
    rows=study()[1]
    for label, subset in [('Members',[x for x in rows if x['member']]),('Other cutouts',[x for x in rows if not x['member'] and x['product']=='TESScut aperture']),('SPOC',[x for x in rows if x['product']=='SPOC'])]:
        print(label,len(subset))
        for key in list(rows[0])[6:]:
            v = [x[key] for x in subset if x[key] is not None]
            if v:
                print(key,len(v),sum(y>0 for y in v),np.round(np.percentile(v,[25,50,75]),2))

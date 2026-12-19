"""Contemporaneous controls from Selections 1 and 2 for pulse-like single events."""
from collections import defaultdict
import json

import numpy as np
from scripts.search.selection4_parent import ROOT, OUT, read, dump
from scripts.search.selection12_single_metrics import camera, series
from scripts.common.pulse_search import fit_pulse
from scripts.search.selection3_review import write_table


def main():
    folder = OUT/'checks'/'controls'
    folder.mkdir(exist_ok=True)
    controls = defaultdict(list)
    for r in read(ROOT/'results/selection12_single_review_20261212/sectors.csv'):
        controls[int(r['sector']),int(r['camera'])].append(r)
    groups = defaultdict(list)
    saved = []
    for item in read(OUT/'checks/frames.csv'):
        key = item['event_id']
        dst = folder/(key+'.json')
        if dst.exists():
            saved.append(json.loads(dst.read_text()))
            continue
        r = json.loads((OUT/'checks'/(key+'.json')).read_text())
        sid, sector = r['source_id'],r['sector']
        m = json.loads((OUT/'sectors'/f'{sid}_s{sector:04d}.json').read_text())['sector']
        cam,ccd = camera(ROOT/m['path'])
        groups[sector,cam].append(dict(event_id=key,tic_id=r['tic_id'],sector=sector,camera=cam,ccd=ccd,
            center_btjd=r['discovery_btjd'],width_days=r['hours']/24,local_ppm=r['local_ppm']))
    for key, events in groups.items():
        results = defaultdict(list)
        for row in controls[key]:
            data = series(row['label'])
            for v in events:
                if v['tic_id']==row['tic_id']:
                    continue
                fit = fit_pulse(data['time'],data['flux'],v['center_btjd'],v['width_days'],
                                bin_days=float(row['search_bin_days']))
                if fit:
                    results[v['event_id']].append((fit['local_snr'],fit['amplitude_ppm'],int(row['ccd'])))
        for v in events:
            a = np.array(results[v['event_id']])
            v['controls'] = len(a)
            if len(a):
                v.update(n_above_3=int((a[:,0]>=3).sum()),n_above_5=int((a[:,0]>=5).sum()),
                         median_snr=float(np.median(a[:,0])),median_ppm=float(np.median(a[:,1])),
                         same_ccd=int((a[:,2]==v['ccd']).sum()),
                         same_ccd_above_3=int(((a[:,2]==v['ccd'])&(a[:,0]>=3)).sum()))
            dump(folder/(v['event_id']+'.json'),v)
            saved.append(v)
    write_table(OUT/'checks/controls.csv',saved)
    print('Checked',len(saved),'windows')


if __name__=='__main__':
    main()

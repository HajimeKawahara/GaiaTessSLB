"""Save explicit manual decisions keyed to a fixed review sheet."""
import csv
import json
from scripts.search.finish_sample import OUT
from scripts.common.pulse_search import write_csv


def record(round_number,groups):
    source={int(r['review_index']):r for r in csv.DictReader((OUT/f'review_round{round_number}.csv').open())}
    path=OUT/'vetting_decisions.csv'
    rows={r['event_id']:r for r in csv.DictReader(path.open())} if path.exists() else {}
    changed=set()
    for category,reason,indices in groups:
        for index in indices:
            assert index not in changed;changed.add(index)
            r={**source[index],**rows.get(source[index]['event_id'],{})}
            r.update(review_round=round_number,vetting_category=category,reason=reason,manual_lightcurve_review=True,
                vetting='pixel review required' if category=='pending' else 'retained' if category in ['candidate','unclassified single event'] else 'rejected',
                lightcurve_diagnostic=f'plots/review_round{round_number}_{index//5+1:03d}.png',
                vetting_scope='Self-lensing signal associated with the selected Gaia orbit; not a classification of all system components.')
            pixel=OUT/'pixels'/(r['event_id']+'.json')
            if pixel.exists() and json.loads(pixel.read_text()).get('complete'):r['pixel_diagnostic']='pixels/'+r['event_id']+'.png'
            rows[r['event_id']]=r
    write_csv(path,list(rows.values()))
    print('Recorded',len(changed),'decisions in round',round_number,';',len(rows),'total;',sum(r['vetting']=='pixel review required' for r in rows.values()),'awaiting image decision')

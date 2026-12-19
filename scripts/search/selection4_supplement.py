"""Supplement the nominal ranking with the unocculted point-lens envelope."""
import json

from scripts.search.selection4_checks import SCREEN, CHECK, check
from scripts.search.selection4_parent import dump
from scripts.search.selection3_review import write_table


def selected(e):
    if e['review_priority']=='high' or not e['rv_timing_priority']:
        return False
    if not (e['repeat_priority'] or e['photometric_priority']):
        return False
    amp = (e.get('raw_local_fit') or {}).get('amplitude_ppm') or 0
    height = e.get('geometry_amplitude_ppm_q005_q50_q995')
    duration = e.get('geometry_duration_days_q005_q50_q995')
    return bool(height and duration and 0 < amp <= 1.5*height[2]
                and .5*duration[0] <= e['duration_days'] <= 1.4*duration[2])


def main():
    events = []
    for path in (SCREEN/'targets').glob('*.json'):
        target = json.loads(path.read_text())
        for item in target['singles'] + ([target['periodic']] if target['periodic'] else []):
            if selected(item):
                keys = ('source_id','tic_id','event_id','sector','period_days','center_btjd',
                        'duration_days','rv_timing_priority','repeat_priority')
                events.append(dict(kind='single' if 'score' in item else 'periodic',
                                   **{k:item.get(k) for k in keys}))
    events.sort(key=lambda r:r['event_id'])
    write_table(SCREEN/'supplement.csv',events)
    print('Supplement',len(events),flush=True)
    records=[]
    for event in events:
        dst = CHECK/(event['event_id']+'.json')
        record = json.loads(dst.read_text()) if dst.exists() else {}
        if not record or record.get('pixel_error'):
            record = check(event)
            dump(dst,record)
        records.append(record)
    write_table(CHECK/'supplement.csv',records)
    print('Checks',len(records),'native',sum(bool(r.get('native_pass')) for r in records),
          'pixel errors',sum(bool(r.get('pixel_error')) for r in records))


if __name__ == '__main__':
    main()

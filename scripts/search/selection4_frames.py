"""Use the same nine time slices and fixed-sky aperture test as Selections 1 and 2."""
from scripts.search.selection4_parent import OUT, read
from scripts.search import selection12_single_frames as images
from scripts.search.selection3_review import write_table


def run():
    images.PIX = OUT/'pixels'
    images.FRAMES = OUT/'frames'
    images.FRAMES.mkdir(exist_ok=True)
    rows = []
    events = read(OUT/'checks/priority_checks.csv')
    supplement = OUT/'checks/supplement.csv'
    if supplement.exists():
        events.extend(read(supplement))
    for row in events:
        if row.get('native_pass') != 'True' and not (row['kind']=='single' and row['repeat']=='True'):
            continue
        v = images.measure(dict(row, review_id=row['event_id']))
        rows.append(dict(tic_id=row['tic_id'], sector=row['sector'], **v))
    write_table(OUT/'checks/frames.csv', rows)
    print('Measured', sum(r['image_status']!='unavailable' for r in rows), 'of', len(rows))


if __name__ == '__main__':
    run()

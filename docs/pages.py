"""Render one Sphinx source per TIC, with one row per physical target."""
import csv
import json
from shutil import copyfile
from collections import Counter
from pathlib import Path
from statistics import median
from textwrap import indent

from jinja2 import Environment, FileSystemLoader

import selection6
from snapshot import EVIDENCE, FIVE, FP_REVIEW, MOTION, RECORD, digest, display_file, load_catalog

DOC = Path(__file__).resolve().parent
ROOT = DOC.parent
STATIC = DOC/'_static'
env = Environment(loader=FileSystemLoader(DOC/'_templates'),autoescape=True,trim_blocks=True,lstrip_blocks=True)
NAMES = dict(MOVE='Moving source', COMMON='Shared signal', REDUCTION='Extraction', OFF='Off target',
             SKY='Background', SHIFT='Image shift')
COLORS = ['#296aa0','#b54c23','#007868','#844996','#b08000','#c43866','#5e7939','#303342']


def write(path, content):
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists() or path.read_text()!=content:
        path.write_text(content)


def export(name, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (STATIC/name).open('w',newline='') as stream:
        w=csv.DictWriter(stream,keys,lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def number(value,precision=0):
    return f'{float(value):.{precision}f}' if value is not None else '—'


def breakdown(rec, objects, events):
    counts=rec['motion_counts']
    added=[e for e in events if e.get('motion_id')]
    original=[e for e in events if e['selection']!='5' and not e.get('motion_id')]
    assert sum(counts['added'])==len(added)
    rows=[]
    for i in range(4):
        key=str(i+1)
        rows.append(dict(selection=i+1,**{k:counts[k][i] for k in
                   ('triggers','shape','sequences','archived','nominated','added','old_move','new_move')},
                   listed=sum(o['selection']==i+1 for o in objects),
                   reviewed=rec['selection_counts']['single_triggers_reviewed'][i],
                   fp=rec['selection_counts']['fp_events_listed'][i],
                   sources=rec['selection_counts']['sources'][i],usable=rec['selection_counts']['usable'][i]))
    total={key:sum(r[key] for r in rows) for key in rows[0] if key!='selection'}
    total['selection']='Total'
    return dict(rows=rows,total=total,prior=len(original),all_moves=sum(e['pattern']=='MOVE' for e in events),
                missing=sum(counts['unavailable']),flagged=sum(counts['flags_listed']),
                recovered=sum(counts['flag_recovery']),add_tics=len({e['tic_id'] for e in added}))


ECLIPSE = EVIDENCE/'20261225/tic274625582_eclipses.json'
PULSE = EVIDENCE/'20261225/tic274625582_pulse.json'


JOINT = EVIDENCE/'20261226/tic274625582/site.json'
FOLLOWUP = (ECLIPSE, PULSE, JOINT)


def joint_fit():
    base = ROOT/'catalogs/tic274625582/joint'
    record = json.loads(JOINT.read_text())
    assert record['tic_id']=='274625582' and record['source_id']=='1419782601691058304'
    for name in record['web_files']:
        src = base.parent/name
        assert digest(src)==record['files'][src.relative_to(ROOT).as_posix()],name
        dst = STATIC/'tic274625582'/name
        dst.parent.mkdir(parents=True,exist_ok=True)
        copyfile(src,dst)
    with (base/'parameters.csv').open() as f:
        params = list(csv.DictReader(f))
    d = json.loads((base/'diagnostics.json').read_text())
    by_name = {r['parameter']:r for r in params}
    return dict(d, parameters=params, by_name=by_name,
                peak=by_name['Net primary brightening']['median'],
                eclipse=by_name['Predicted secondary eclipse depth'],
                star_type=record['star_type'])


def pulse_check():
    """Verify both observational records. Keep previous download URLs usable."""
    base = ROOT/'catalogs/tic274625582'
    destination = STATIC/'tic274625582'
    for evidence in (ECLIPSE, PULSE):
        record = json.loads(evidence.read_text())
        assert record['tic_id']=='274625582' and record['source_id']=='1419782601691058304'
        for name in record['web_files']:
            src = base/name
            assert digest(src)==record['files'][src.relative_to(ROOT).as_posix()],name
            (destination/name).parent.mkdir(exist_ok=True, parents=True)
            copyfile(src,destination/name)
    with (base/'pulse/positions.csv').open() as f:
        rows = list(csv.DictReader(f))
    with (ROOT/'catalogs/selection6/lead_orbit_visits.csv').open() as f:
        visits = [r for r in csv.DictReader(f) if r['model_id']=='valid.dense.chord']
    assert [r['sector'] for r in visits] == [r['sector'] for r in rows]
    omit = record['sensitivity']['omitted']
    keep = [r for r in visits if int(r['sector']) not in omit]
    weights = [float(r['error'])**-2 for r in keep]
    mean = sum(float(r['ppm'])*w for r,w in zip(keep,weights))/sum(weights)
    return dict(rows=rows, tmag=record['tmag'], inside=sum(int(r['inside_p95']) for r in rows),
                url=json.loads((base/'pulse/sources.json').read_text())['url'],
                reduced=round(mean), error=round(sum(weights)**-.5))


def openorbit_catalog(six, table):
    """Build the combined index while retaining the earlier event catalog."""
    import pymupdf as pdf

    folder = STATIC / 'selection6'
    with pdf.open(folder / 'followup_274625582.pdf') as report:
        for name, page, clip in [('pulse', 0, (31,225,595,665)), ('orbit', 2, (31,138,595,390))]:
            report[page].get_pixmap(matrix=pdf.Matrix(2,2), clip=clip).save(folder / (name+'.png'))
            six['downloads'].append(name+'.png')
    six['joint'] = joint_fit()
    body = env.get_template('openorbit_slc.html').render(pulse=pulse_check(),**six)
    title = 'TIC 274625582'
    write(DOC/'objects/274625582.rst', title+'\n'+'='*len(title)+'\n\n.. raw:: html\n\n'+indent(body,'   ')+'\n')
    payload = six['sources']
    keys = ['tic_id','gaia_dr4_source_id','category','selection','period_days','height_ppm',
            'count','star_type','wd_mass_msun','page']
    combined = {r['gaia_dr4_source_id']:{k:r.get(k,'') for k in keys} for r in table}
    selected = []
    for sid, tic, _, _, _, sectors, missing, _ in payload['members']:
        review = payload['reviews'][sid]
        tag = review['code']
        if sid in combined:
            row = combined[sid]
            assert row['category'] == tag
            row['selection'] = str(row['selection']) + ',6'
        else:
            row = dict(tic_id=tic, gaia_dr4_source_id=sid, category=tag, selection='6',
                       period_days=review['period'], page=f'selection6.html?gaia={sid}#sources')
            combined[sid] = row
            if tag == 'SLC':
                assert tic == '274625582'
                fit = six['joint']
                row.update(period_days=fit['catalog']['period_days'], page='objects/274625582.html',
                           height_ppm=fit['catalog']['height_ppm'], count=fit['primary_windows'],
                           wd_mass_msun=fit['catalog']['wd_mass_msun'])

        row.update(openorbit_review=review['label'], usable_sectors=sectors, no_nss_solution=missing)
        if tag == 'FP':
            # A shared star can have a different FP trigger in each search.
            # Preserve earlier measurements in the merged view.
            fp = dict(period_days=review['period'], height_ppm=review['peak'],
                      count=len(review['events']), page=f'selection6.html?gaia={sid}#sources')
            row.update({'openorbit_'+k:v for k,v in fp.items()})
            if sid not in six['overlap']:
                row.update(fp)
            selected.append({**row, **fp})
        else:
            selected.append(row)
    assert len(combined) == six['total'] and len(selected) == six['listed']
    six['fp_rows'] = [r for r in selected if r['category']=='FP']
    # Retain the historical Selection 6 CSV column order.
    combined['1419782601691058304']['star_type'] = six['joint']['star_type']
    export('catalog-all.csv',list(combined.values()))
    export('selection6/listed.csv',selected)
    six['downloads'].append('listed.csv')


def generate(app):
    # The catalog has its own offline filter. No separate full-text search page.
    app.builder.search = False
    rec=load_catalog()
    app.config.html_context['catalog_date']=rec['date']
    objects=rec['objects']
    six=selection6.prepare(rec['six'],objects,STATIC)
    app.config.html_context['selection6_index']=six['index_hash']
    members=rec['shared_events']
    shared={r['tic_id'] for r in members}
    def order(o):
        if o['category']!='FP':
            return (0, ['SLB','SLC','Hold','Variable'].index(o['category']))
        return (1, list(NAMES).index(o['events'][0]['pattern']), o['tic_id']!='402266644', int(o['tic_id']))
    objects.sort(key=order)
    notes=rec['slc_notes']
    env.globals.update(num=number, paper=rec['paper'], shared=shared, names=NAMES, colors=COLORS,
                       credit=notes['first_identification'],
                       totals=Counter(o['category'] for o in objects), selections=sorted({o['selection'] for o in objects}))
    table=[]
    centroids=[]
    for i,r in enumerate(objects):
        tic=r['tic_id']
        assert digest(display_file(ROOT/rec['display_directory'],r))==r['display_sha256']
        flat={k:v for k,v in r.items() if k not in ('events','centroids','display_sha256','display_file')}
        flat.update(page=f'objects/{tic}.html',sector105=tic in shared,
                    review_ids='|'.join(e['review_id'] for e in r['events']),
                    fp_sectors='|'.join(e['sector'] for e in r['events']))
        table.append(flat)
        for m in r['centroids']:
            xy=m.get('offset',[None,None])
            centroids.append(dict(tic_id=tic,gaia_dr4_source_id=r['gaia_dr4_source_id'],selection=r['selection'],
                                  **{k:v for k,v in m.items() if k!='offset'},east_arcsec=xy[0],north_arcsec=xy[1]))
        title='TIC '+tic
        body=env.get_template('star.html').render(r=r,loc=[m for m in r['centroids'] if 'offset' in m],
                                                  note=notes['systems'].get(tic), in_openorbit=r['gaia_dr4_source_id'] in six['overlap'],
                                                  prev=objects[i-1] if i else None,following=objects[i+1] if i+1<len(objects) else None)
        text=title+'\n'+'='*len(title)+'\n\n.. raw:: html\n\n'+indent(body,'   ')+'\n'
        write(DOC/'objects'/(tic+'.rst'),text)
    export('catalog.csv',table)
    openorbit_catalog(six,table)
    events=[e for r in objects for e in r['events']]
    export('events.csv',events)
    (STATIC/'moving-sources.csv').write_bytes(MOTION.read_bytes())
    stats=breakdown(rec,objects,events)
    write(DOC/'_generated/motion.html',env.get_template('motion.html').render(**stats))
    s5=[o for o in objects if o['selection']==5]
    five=rec['five']
    r5=dict(selection=5,listed=len(s5),sources=five['search']['targets'],
            usable=five['reconciliation']['totals']['with_photometry'],reviewed=five['singles'],
            fp=rec['selection_counts']['fp_events_listed'][4])
    stats['rows'].append(r5)
    for key in ('listed','fp'):
        stats['total'][key]+=r5[key]
    write(DOC/'_generated/selections.html',env.get_template('selections.html').render(**stats, six=six))
    for name in rec['ledgers']:
        (STATIC/('selection5-'+name)).write_bytes((FIVE/name).read_bytes())
    (STATIC/'selection5-review.pdf').write_bytes((FIVE/'review.pdf').read_bytes())
    periodic=rec['periodic_review']
    for name in periodic['outputs']:
        (STATIC/('selection5-periodic-'+name)).write_bytes((FIVE/'periodic_review'/name).read_bytes())
    for obj in s5:
        if obj['category']=='SLC':
            note=notes['systems'][obj['tic_id']]
            source=EVIDENCE/note['note']
            (STATIC/obj['report']).write_bytes(source.read_bytes())
            export('selection5-'+obj['tic_id']+'-parameters.csv',note['parameters'])
    write(DOC/'_generated/selection5.html',env.get_template('selection5.html').render(
        objects=s5,review=five,periodic=periodic,search=five['search'],screen=five['screen'],listed=r5['fp']))
    export('centroids.csv',centroids)
    export('sector105.csv',[r for r in rec['sector105'] if r['member']])
    (STATIC/'selection4-fp.csv').write_bytes(FP_REVIEW.read_bytes())
    s4=[o for o in objects if o['selection']==4]
    s4variables=sorted((o for o in s4 if o['category']=='Variable'),key=lambda o:o['period_days'])
    with FP_REVIEW.open() as f:
        broad=list(csv.DictReader(f))
    counts=Counter(r['pattern'] for r in broad)
    listed=Counter(e['pattern'] for o in s4 for e in o['events'])
    write(DOC/'_generated/selection4.html',env.get_template('selection4.html').render(
        variables=s4variables,listed=listed,broad=counts,broad_tics=len({r['tic_id'] for r in broad}),
        listed_tics=sum(o['category']=='FP' for o in s4),added=stats['rows'][3]['added']))
    write(DOC/'_generated/selection6.html',env.get_template('selection6.html').render(**six))
    src=env.get_template('catalog.html').render(objects=objects,six=six)
    write(DOC/'_generated/catalog.html',src)
    systems=[r for r in objects if r['category']=='SLB']
    write(DOC/'_generated/slb56.html',env.get_template('slb56.html').render(systems=systems))
    stats=[]
    for label,product,selected in [(f'{len(shared)} listed targets','TESScut aperture',True),('Other TESScut targets','TESScut aperture',False),('SPOC targets','SPOC',False)]:
        group=[x for x in rec['sector105'] if x['product']==product and x['member']==selected]
        for kind in ['aperture','prepared']:
            vals=[[x[kind+'_'+str(h)+'h'] for x in group] for h in [24,12,0]]
            stats.append((label,kind,len(group),sum(u>0 for u in vals[-1]),*(median(u) for u in vals)))
    write(DOC/'_generated/case.html',env.get_template('case.html').render(members=members,stats=stats))
    write(STATIC/'provenance.json',json.dumps(dict(release=app.config.release,date=rec['date'],
          record=RECORD.relative_to(ROOT).as_posix(),
          record_sha256=digest(RECORD),parents=rec['parents'],paper=rec['paper'],
          followup={p.relative_to(ROOT).as_posix():digest(p) for p in FOLLOWUP},
          outputs={f.relative_to(STATIC).as_posix():digest(f) for f in
                   sorted([*STATIC.glob('*.csv'),*STATIC.glob('selection5-*.pdf'),*STATIC.glob('slc/*.png'),
                           *(STATIC/'tic274625582'/f for p in FOLLOWUP for f in json.loads(p.read_text())['web_files']),
                           *(STATIC/'selection6'/f for f in [*six['downloads'],'sources.js'])])}),indent=2)+'\n')

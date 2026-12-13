"""Render one Sphinx source per TIC, with one row per physical target."""
import csv
import json
from hashlib import sha256
from pathlib import Path
from statistics import median
from textwrap import indent

from jinja2 import Environment, FileSystemLoader

DOC = Path(__file__).resolve().parent
ROOT = DOC.parent
STATIC = DOC/'_static'
RECORD = ROOT/'mceg/evidence/20261213/pulse_catalog.json'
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


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def generate(app):
    # The catalog has its own offline filter. No separate full-text search page.
    app.builder.search = False
    rec=json.loads(RECORD.read_text())
    app.config.html_context['catalog_date']=rec['date']
    objects=rec['objects']
    members=sorted((x for o in objects for x in o['events'] if x['sector']=='105' and x['pattern']=='COMMON'),
                   key=lambda r:(r['camera'],r['ccd'],int(r['tic_id'])))
    shared={r['tic_id'] for r in members}
    def order(o):
        if o['category']!='FP':
            return (0,)
        return (1, list(NAMES).index(o['events'][0]['pattern']), o['tic_id']!='402266644', int(o['tic_id']))
    objects.sort(key=order)
    env.globals.update(num=number, paper=rec['paper'], shared=shared,names=NAMES, colors=COLORS)
    table=[]
    centroids=[]
    for i,r in enumerate(objects):
        tic=r['tic_id']
        assert digest(ROOT/rec['display_directory']/(tic+'.npz'))==r['display_sha256']
        flat={k:v for k,v in r.items() if k not in ('events','centroids','display_sha256')}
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
                                                  prev=objects[i-1] if i else None,following=objects[i+1] if i+1<len(objects) else None)
        text=title+'\n'+'='*len(title)+'\n\n.. raw:: html\n\n'+indent(body,'   ')+'\n'
        write(DOC/'objects'/(tic+'.rst'),text)
    export('catalog.csv',table)
    export('events.csv',[e for r in objects for e in r['events']])
    export('centroids.csv',centroids)
    export('sector105.csv',[r for r in rec['sector105'] if r['member']])
    src=env.get_template('catalog.html').render(objects=objects)
    write(DOC/'_generated/catalog.html',src)
    systems=[r for r in objects if r['category']=='SLB']
    write(DOC/'_generated/slb56.html',env.get_template('slb56.html').render(systems=systems))
    stats=[]
    for label,product,selected in [('31 listed targets','TESScut aperture',True),('Other TESScut targets','TESScut aperture',False),('SPOC targets','SPOC',False)]:
        group=[x for x in rec['sector105'] if x['product']==product and x['member']==selected]
        for kind in ['aperture','prepared']:
            vals=[[x[kind+'_'+str(h)+'h'] for x in group] for h in [24,12,0]]
            stats.append((label,kind,len(group),sum(u>0 for u in vals[-1]),*(median(u) for u in vals)))
    write(DOC/'_generated/case.html',env.get_template('case.html').render(members=members,stats=stats))
    write(STATIC/'provenance.json',json.dumps(dict(release=app.config.release,date=rec['date'],
          record='mceg/evidence/20261213/pulse_catalog.json',
          record_sha256=digest(RECORD),parents=rec['parents'],paper=rec['paper'],
          outputs={f.name:digest(f) for f in sorted(STATIC.glob('*.csv'))}),indent=2)+'\n')

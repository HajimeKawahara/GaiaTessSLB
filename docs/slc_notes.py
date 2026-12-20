"""Prepare the two Selection 5 candidate pages from the cited English notes.

This refresh needs Poppler. Normal Sphinx builds read the saved tables and plots.
"""
from hashlib import sha256
import json
from pathlib import Path
import re
import struct
import subprocess

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT/'mceg/evidence'
DATED = EVIDENCE/'20261220'
PLOTS = ROOT/'docs/_static/slc'
POST = 'https://skydex.org/tess-gaia-dr4-double-self-lensing-candidates'
DOI = '10.5281/zenodo.25403884'
SYSTEMS = {
    '63082902': ('A', 4, 39, 'Eight primary windows show brightening. The secondary eclipse and '
                 'far-ultraviolet flux constrain the white dwarf radius. Its interpretation depends '
                 'on flux extraction and on the assumed relation between emitting and occulting radii.'),
    '52869343': ('B', 3, 35, 'All eleven primary windows in the joint fit favour brightening. '
                 'The secondary eclipse remains undetected and a dark lens also fits the data.'),
}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def document_table(text):
    """Transcribe Table 1 directly at the published precision, including negative values."""
    lines = text.split('Orbit and astrometry', 1)[1].split('Timing and amplitudes', 1)[0]
    group = 'Orbit and astrometry'
    rows = []
    for line in lines.splitlines():
        if not line.strip():
            continue
        parts = re.split(r'\s{2,}', line.strip())
        if len(parts)==1:
            group, = parts
            assert group in ('Luminous star and companion', 'Conjunctions and fluxes', 'Noise and dilution')
            continue
        name, unit, *values = parts
        values = [s.replace('−','-') for s in values]
        lo,mid,hi = map(float,values)
        assert lo <= mid <= hi
        # Keep both radius units and the section labels printed in the note.
        name = (name.replace('90◦ |','90°|').replace('f (M )','f(M)').replace('2 ,','2,')
                    .replace('F2 /F1','F2/F1').replace('R2 /Rth','R2/Rth'))
        rows.append(dict(section=group,parameter=name,unit=unit,p16=values[0],median=values[1],p84=values[2]))
    return rows


def make_figures(folder, sources):
    """Render exactly the standalone plot PDFs included by the English note."""
    key = folder.name
    source = (folder/(key+'_report.tex')).read_text()+'\n'+(folder/(key+'_en.tex')).read_text()
    plots = re.findall(r'\\includegraphics\[[^]]+\]\{([^}]+\.pdf)\}',source)
    names = ['field','fit','phase','aperture']
    if key=='tic63082902':
        names += ['radius','relation']
    output = {}
    for kind,name in zip(names,plots,strict=True):
        path = folder/name
        if not path.is_file():
            path = folder/'comparison'/name
        sources.add(path)
        png = PLOTS/f'{key}-{kind}.png'
        width = 1600 if kind=='phase' else 2400
        subprocess.run(['pdftocairo','-png','-singlefile','-scale-to',str(width),
                        path,png.with_suffix('')],check=True)
        w,h = struct.unpack('>II',png.read_bytes()[16:24])
        output[kind] = dict(file=png.name,width=w,height=h,sha256=digest(png),
                            source=path.relative_to(EVIDENCE).as_posix())
    return output


def prepare():
    PLOTS.mkdir(parents=True,exist_ok=True)
    base = json.loads((DATED/'pulse_catalog.json').read_text())
    before = DATED/'selection5_periodic_review.json'
    periodic = json.loads(before.read_text())
    assert periodic['parents']['20261220/pulse_catalog.json']==digest(DATED/'pulse_catalog.json')
    assert periodic['status']=='Catalog v0.4.1'
    sources = {before}
    systems = {}
    replaced = {}
    for tic,(letter,pages,nrows,summary) in SYSTEMS.items():
        key = 'tic'+tic
        folder = DATED/key
        pdf = folder/(key+'_en.pdf')
        sources.update([pdf,folder/'README.md'])
        for path in (pdf,folder/'README.md'):
            old = base['parents'].get(path.relative_to(EVIDENCE).as_posix())
            if old and old!=digest(path):
                replaced[path.relative_to(EVIDENCE).as_posix()]=old
        text = subprocess.check_output(['pdftotext','-layout',pdf,'-'],text=True)
        assert text.count('\f')==pages
        g,t = re.search(r'G\s*=\s*([\d.]+)\s+T\s*=\s*([\d.]+)',text).groups()
        table = text.split('\f')[2]
        assert f'SkyDex Candidate {letter}' in table and 'Jiménez Alba (2026)' in table and DOI in table
        urls = subprocess.check_output(['pdfinfo','-url',pdf],text=True)
        assert POST in urls and 'https://doi.org/'+DOI in urls
        assert f'TIC {tic}' in table and periodic['candidates'][tic] in table
        params = document_table(table)
        assert len(params)==nrows
        row, = [r for r in base['objects'] if r['tic_id']==tic]
        assert abs(float(g)-row['g_mag'])<=.000501 and abs(float(t)-row['t_mag'])<=.000501
        for label,field in [('Orbital period','period_days'), ('Primary conjunction','epoch_btjd'),
                            ('Net primary brightening','height_ppm'), ('White dwarf mass','wd_mass_msun')]:
            r, = [x for x in params if x['parameter'].startswith(label)]
            for k,delta in [('p16',-row[field+'_minus']),('median',0),('p84',row[field+'_plus'])]:
                precision = len(r[k].partition('.')[2])
                assert f'{row[field]+delta:.{precision}f}'==r[k],(field,k,r[k])
        systems[tic]=dict(candidate=letter,source_id=periodic['candidates'][tic],pages=pages,g_mag=g,t_mag=t,
                          note=pdf.relative_to(EVIDENCE).as_posix(),summary=summary,parameters=params,
                          figures=make_figures(folder,sources))
    record=dict(schema=1,date='2026-12-20',status='Catalog v0.4.2',selection=5,
                scope='Candidate pages based on the English analysis notes. The two SLC classifications and the joint fits are unchanged.',
                first_identification=dict(post=POST,posted='2026-12-19',author='David Jiménez Alba',doi=DOI,
                    scope='First identification as self-lensing candidates. The follow-up uses the same TESS exposures.'),
                systems=systems,replaced_parent_sha256=replaced,
                parents={p.relative_to(EVIDENCE).as_posix():digest(p) for p in sorted(sources)})
    (DATED/'selection5_slc_notes.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
    for tic,s in systems.items():
        print(tic,s['candidate'],len(s['parameters']),'parameters,',len(s['figures']),'plots')


if __name__=='__main__':
    prepare()

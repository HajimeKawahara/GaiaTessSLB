"""Translate text layers of the frozen reports without changing the plots."""
from pathlib import Path
import json
import re

import matplotlib
import pymupdf as pdf

DOC = Path(__file__).parent
CJK = re.compile(r'[\u3040-\u30ff\u3400-\u9fff]')
FONT = Path(matplotlib.get_data_path()) / 'fonts' / 'ttf' / 'DejaVuSans.ttf'


def translate_report(source, target, count):
    phrases = json.loads((DOC / 'report_text.json').read_text(encoding='utf-8'))
    font = pdf.Font(fontfile=str(FONT))
    with pdf.open(source) as doc:
        assert len(doc) == count
        for page in doc:
            lines = [line for block in page.get_text('dict', flags=0)['blocks']
                     for line in block['lines']]
            pending = []
            for line in lines:
                spans = line['spans']
                raw = ''.join(s['text'] for s in spans).strip()
                if not CJK.search(raw):
                    continue
                text = phrases[raw]
                x, y, right, bottom = line['bbox']
                mid = (y + bottom) / 2
                size = spans[0]['size']
                vertical = abs(line['dir'][1]) > .9
                if vertical:
                    page.add_redact_annot(((x+right)/2-.2, y, (x+right)/2+.2, bottom), fill=False)
                    available = bottom-y
                else:
                    page.add_redact_annot((x, mid-.4, right, mid+.4), fill=False)
                    edge = min([page.rect.width-18] + [
                        other['bbox'][0]-4 for other in lines
                        if other['bbox'][1] < mid < other['bbox'][3] and other['bbox'][0] >= right
                    ])
                    # Keep legends within their plot and allow full-width prose to expand.
                    available = min(edge-x, max(right-x+10, (right-x)*1.22))
                    if x < 55 and right > page.rect.width*.6:
                        available = edge-x
                size = min(size, available / font.text_length(text, fontsize=1))
                color = pdf.sRGB_to_pdf(spans[0]['color'])
                pos = (x+(right-x)*.73, bottom) if vertical else (x,mid+size*.34)
                pending.append((pos,text,size,color,90 if vertical else 0))
            if pending:
                page.apply_redactions(images=0, graphics=0)
                page.insert_font(fontname='English',fontfile=str(FONT))
                for pos,text,size,color,rotation in pending:
                    page.insert_text(pos, text, fontsize=size, fontname='English',
                                     color=color, rotate=rotation)
            assert not CJK.search(page.get_text()), (source,page.number)
        doc.set_metadata({'title':source.stem.replace('_', ' ') + ' · Selection 6'})
        doc.subset_fonts()
        doc.save(target, garbage=4, deflate=True, no_new_id=True)

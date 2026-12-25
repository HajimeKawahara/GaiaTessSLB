"""Publish the English version at both current and legacy model-tree URLs."""
from pathlib import Path


def english_viewer(source):
    # The standalone MCEG viewer bundles both locales even in its English file.
    # Keep its original graph, English strings and application code intact.
    start = 'x.createElement("div",{className:"language","aria-label":"Language / '
    end = 'l&&x.createElement("button",{disabled:v||w,title:i.exportHint'
    assert source.count(start) == source.count(end) == 1
    source = source[:source.index(start)] + source[source.index(end):]
    init = '[t,r]=J.useState(()=>{if(e.lang)return e.lang;'
    assert source.count(init) == 1
    return source[:source.index(init)] + '[t,r]=J.useState("en")' + source[source.index(',i=Wp[t]',source.index(init)):]


def publish_viewers(app, exception):
    if exception or app.builder.name != 'html':
        return
    root = Path('_static/model-trees')
    for src in (Path(app.srcdir)/root/'en').iterdir():
        if src.suffix not in ('.html', '.pdf'):
            continue
        data = src.read_bytes()
        if src.suffix == '.html':
            data = english_viewer(data.decode()).encode()
        for locale in ('en', 'ja'):
            dest = Path(app.outdir)/root/locale/src.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)

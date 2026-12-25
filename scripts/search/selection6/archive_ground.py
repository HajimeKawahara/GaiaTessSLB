"""Freeze the already checked ZTF outputs without a new photometry run.

The 137-star table was complete in the preflight directory before the
cutoff. This is an archival transfer, not an execution of the original fit.
"""
from . import CAT,OUT,ROOT,dump,load,sha


def archive():
    src=OUT/'smoke/held_ground'
    dest=OUT/'held_ground'
    doc=load(src/'checks.json')
    assert doc['summary']['stars']==137 and doc['summary']['links']==274 and doc['summary']['tests']==272
    expected={'ztf_held_'+k+'.csv.gz' for k in ('links','tests','curves','epochs','neighbors','peers')}
    assert set(doc['files'])==expected
    assert not (dest/'checks.json').exists()
    for name,h in doc['files'].items():
        assert sha(src/name)==h and not (CAT/name).exists()
    for path,h in doc['inputs'].items():
        assert sha(ROOT/path)==h
    for name,h in doc['files'].items():
        with (CAT/name).open('xb') as out:
            out.write((src/name).read_bytes())
        assert sha(CAT/name)==h
    doc.update(archived_from=str(src.relative_to(ROOT)),
               provenance='Full 137-star preflight completed before the cutoff. This trial checks and copies the tables.')
    doc['inputs'].update({str((src/k).relative_to(ROOT)):sha(src/k) for k in [*doc['files'],'checks.json']})
    dump(dest/'checks.json',doc)
    print(doc['summary'])


if __name__=='__main__':
    archive()

"""Use the Selection 6 survey ledgers unchanged for the separate faint batch."""
import argparse
from . import CAT, OUT, BATCH, dump, load, sha
from . import roster
from scripts.search.selection3_review import write_table


def join():
    targets = roster.index(OUT/'targets.csv')
    flags = roster.index(OUT/'flags.csv')
    extra = roster.index(OUT/'other_nss.csv')
    assert targets.keys()==flags.keys()
    assert {s for s,t in targets.items() if t['nss_class']=='none'}==extra.keys()
    assert load(OUT/'selection.json')['targets_sha256']==sha(OUT/'targets.csv')
    assert load(OUT/'other_nss.json')['output_sha256']==sha(OUT/'other_nss.csv')
    includes = roster.index(CAT.parent/'targets.csv')
    assert len(targets)==4021 and len(includes)==70219 and targets.keys().isdisjoint(includes)
    rows = []
    for sid,t in targets.items():
        r = roster.merge(t,flags[sid],extra.get(sid,{}),'')
        assert r['new_source'] and not r['prior_photometry'] and r['no_astro_two_body']
        rows.append(dict(r,sample='faint',rough_repeated_snr=t['rough_repeated_snr']))
    return rows


def run(stage,workers,preview,watch):
    assert BATCH=='selection6_faint_20261223'
    roster.BATCHES.clear()
    roster.BATCHES.update(faint=OUT)
    if stage=='roster':
        rows = join()
        counts = roster.count(rows)
        print(counts,flush=True)
        if not preview:
            CAT.mkdir(exist_ok=True,parents=True)
            write_table(CAT/'targets.csv',rows)
            dump(OUT/'membership.json',dict(counts=counts,table=sha(CAT/'targets.csv')))
        return
    assert not preview
    if stage=='sectors':
        from . import audit
        audit.run(workers,watch,0)
    elif stage=='windows':
        from . import windows
        windows.run(workers,watch,0)
    elif stage=='coherent':
        from . import coherent
        coherent.run(workers,0,watch)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=['roster','sectors','windows','coherent'])
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--watch',action='store_true')
    cli.add_argument('--workers',type=int,default=3)
    run(**vars(cli.parse_args()))

"""Verify the release records using the pinned MCEG reader, without reading tickets.

Run in .venv-mceg from the project root. The default checks the local trial
store. --export also installs byte-identical start and finish records for the
closed study. The attempt archive is separate from completed scientific trials.
"""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
import re

from mceg.trial import verify
from mceg.trial_graph import trial_graph

from . import ROOT, OUT, EVIDENCE, dump, load, sha

STORE = ROOT / 'results/trial-store'
PREFIX = 'slb.selection6.'
SUCCESS = ROOT / 'mceg/trials'
ATTEMPTS = EVIDENCE / 'attempts'

# File pairs reviewed against the trial objects. These changes occurred between
# closed exploratory steps and subsequent runs. No drift during a trial is allowed.
EARLIER = {
    ('summary_report', 'scripts/search/selection6/summary_report.py'): (
        '3f31857a9a9de82ca0887591bf17ffbe2a6889dd1ea7fc77980fee120a97c9a3',
        '4757e374c4e870b076205d487164aec3d1e73b98f8f511a97c0cb826e2849082',
        'Separate controls in the p. 17 footnote and verify the original, unchanged combined recovery table.'),
    **{(name, 'catalogs/selection6/selection6.pdf'): (
        'd10e590e5328aba6b5dc308a2b50cdb128ba5eb947411d71e666b8f3bd61a43c',
        '9675ef144f9d3ec3eaa3fe8b79a0c8d38d8f7246f9fb6753ff1e0591e1fea444',
        'Only the p. 17 footnote changed. Forecast counts explicitly separate 133 stars lacking NSS '
        'from 4 controls. The earlier PDF remains in the original run directory. Viewer links are unchanged.')
       for name in ('summary_report','viewer')},
    ('controls', 'scripts/search/selection6/pilot.py'): (
        'd1e48580382a1dc8562d95d3526a09aaf2685e953b72bd593600b6a5ec766112',
        'c1639db5b47ddf6c81ca2b965940c22b351466b6fd31b034871a0a5290f9d467',
        'Added the NSS astrometry indicator to the pilot selector. The control search reads the saved rows.'),
    ('controls', 'scripts/search/selection6/prepare.py'): (
        '02c274f1daf5bfe798d8908b30b89801460c4342b4ca345c7fce39f50729c6f8',
        '4bcb03d139c1eae4a25a817f501871a0fbbaa756e187e844dfccf5499e33378f',
        'Extended the sample to stars without two-body astrometry and defined fallback filters. '
        'All four controls were independently reprocessed in the final catalog.'),
    ('extended_parent', 'scripts/search/selection6/context.py'): (
        '6614341f4d614873bbd469a409dbc62ace4f6e20727bcb4dfdb067ae8c6ae956',
        'b3cdf3e021afceb06ed9ac6865a142412dae66a896e2c3433b73ff5e85fbeee9',
        'Added the extra_targets subcommand and exposed its module to Python process pools.'),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def install(src, dst):
    """Never replace earlier records or copy credentials from the work area."""
    require(src.name in ('start.json', 'finish.json'), src)
    require(not re.search(r'(bearer |access_token=|authorization:|api[_-]?key=|[.]ticket\b)',
                          src.read_text(), re.I), f'Check for private data in {src}')
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        require(src.read_bytes() == dst.read_bytes(), f'Existing metadata differ at {dst}')
    else:
        with dst.open('xb') as out:
            out.write(src.read_bytes())
    require(sha(src) == sha(dst), f'Copy failed at {dst}')


def inspect_trial(row):
    """Run the complete MCEG verification locally, return only a compact summary."""
    if not row['finished_at']:
        return None
    report = verify(row['trial_id'], store=STORE, work=ROOT)
    require(report['state'] == 'closed' and not report['parent_issues'], report['parent_issues'])
    failures = [x for x in report['files'] if x['status'] != 'PASS']
    require(not failures, failures)
    return dict(status=report['status'], finish=report['finish'], files=len(report['files']))


def verified(nodes, workers):
    if workers < 1:
        raise ValueError('Specify a positive number of workers')
    if workers == 1:
        yield from map(inspect_trial, nodes)
    else:
        # Dictionary comparisons, export and lineage remain serial, in
        # trial order. Only the read-only MCEG calls run concurrently.
        with ProcessPoolExecutor(max_workers=workers) as pool:
            yield from pool.map(inspect_trial, nodes)


def collect(export=False, allow_open=False, final='', workers=1):
    env = load(OUT / 'environment.json')
    require(version('mceg') == env['mceg'], 'Review the reader version before export')
    require(env['mceg_revision'] in (ROOT / 'mceg/requirements.txt').read_text(), 'Pin changed')
    graph = trial_graph(store=STORE)
    ids = {x['trial_id'] for x in graph['nodes'] if x['study'].startswith(PREFIX)}
    require(ids, 'No Selection 6 trials found')
    bad = [x for x in graph['invalid'] if x.get('trial_id') in ids]
    require(not bad, bad)
    nodes = sorted((r for r in graph['nodes'] if r['trial_id'] in ids),
                   key=lambda r: r['started_at'])
    ok, incomplete, failed = {}, [], {}
    entries, links, files, changed, historical = [], [], {}, defaultdict(list), []
    for row, report in zip(nodes, verified(nodes, workers), strict=True):
        trial_id, name = row['trial_id'], row['study'][len(PREFIX):]
        if not row['finished_at']:
            incomplete.append(name)
            continue
        finish = report['finish']
        good = finish['execution'] == 'completed'
        require(finish['input_check'] == 'matched', f'Inputs changed in {name}')
        if good:
            require(report['status'] == 'PASS' and finish['capture'] == 'complete', name)
            require(name not in ok, f'Ambiguous completed trial {name}')
            ok[name] = trial_id
        else:
            require(finish['execution'] == 'failed', name)
            failed[trial_id] = finish['summary']
        src = STORE / 'trials' / trial_id
        start = load(src / 'start.json')
        require(start['trial_id'] == trial_id and start['study'] == row['study'], name)
        require(sha(src / 'start.json') == finish['start_sha256'], name)
        require(sha(src / 'finish.json') == row['finish_sha256'], name)
        if good:
            # Additional working tree comparison. verify() itself reads the
            # retained snapshots, except for files explicitly kept by reference.
            for path, pin in {**start['inputs'], **finish['outputs']}.items():
                if not path.startswith(('scripts/', 'catalogs/selection6/', 'mceg/evidence/20261223/')):
                    continue
                if path not in files:
                    files[path] = sha(ROOT / path) if (ROOT / path).is_file() else None
                if files[path] != pin:
                    old = EARLIER.get((name, path))
                    if old and (pin, files[path]) == old[:2]:
                        historical.append(dict(name=name, source=path, snapshot=pin,
                                               working=files[path], review=old[2]))
                    else:
                        changed[path].append(name)
        target = (SUCCESS if good else ATTEMPTS) / trial_id
        if export:
            for k in ('start.json', 'finish.json'):
                install(src / k, target / k)
        entries.append(dict(name=name, trial_id=trial_id, execution=row['execution'],
                            capture=row['capture'], verify=report['status'], input_check=row['input_check'],
                            files=report['files'], directory=target.relative_to(ROOT).as_posix(),
                            start_sha256=finish['start_sha256'], finish_sha256=row['finish_sha256']))
        print(name, report['status'], row['execution'], report['files'], flush=True)
    require(allow_open or not incomplete, f'Still running {incomplete}')
    for edge in graph['edges']:
        if edge['target'] in set(ok.values()):
            require(edge['source'] in set(ok.values()), edge)
            links.append(dict(source=edge['source'], target=edge['target'],
                              finish_sha256=edge['finish_sha256']))
    if final:
        require(final in ok, final)
        lineage = trial_graph(store=STORE, study=PREFIX + final)
        traced = {n['trial_id'] for n in lineage['nodes']}
        require(set(ok.values()) == traced, f'Check ancestry {set(ok.values()) ^ traced}')
    summary = dict(mceg=env['mceg'], revision=env['mceg_revision'], completed=len(ok),
                   open=incomplete, failed_attempts=failed, final=final, entries=entries, edges=links,
                   historical_snapshots=historical, changed_project_files=dict(changed))
    print('Verified', len(ok), 'completed,', len(failed), 'failed attempts,',
          len(incomplete), 'open. Working tree differences', dict(changed))
    if export:
        require(not incomplete and final, 'Specify --final and close all trials before export')
        require(not changed, 'Review project files against the original snapshots')
        dump(EVIDENCE / 'trials.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=1, help='Parallel read-only MCEG checks')
    parser.add_argument('--final', default='', help='Name of the final study, without the prefix')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--allow-open', action='store_true')
    mode.add_argument('--export', action='store_true')
    args = parser.parse_args()
    if args.export and not args.final:
        parser.error('--export requires --final')
    collect(**vars(args))


if __name__ == '__main__':
    main()

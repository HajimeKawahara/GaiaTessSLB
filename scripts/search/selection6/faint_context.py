"""Run the disjoint faint extension without changing either completed batch."""
import runpy
import sys
from . import ROOT


def paths():
    import scripts.search.selection6 as config
    config.BATCH = 'selection6_faint_20261223'
    config.OUT = ROOT/'results'/config.BATCH
    config.SAMPLES = ROOT/'data'/config.BATCH
    config.CAT = config.CAT/'faint'
    return config.OUT


if __name__=='__main__':
    if len(sys.argv)<2 or sys.argv[1] not in {
            'faint_targets','survey','diagnose','review','flags','other_nss','follow','imaging',
            'dynamics','prf','pixels','faint_audit','faint_catalog','faint_checks'}:
        raise SystemExit('Specify a supported command')
    paths()
    name = sys.argv.pop(1)
    runpy.run_module(__package__+'.'+name,run_name='__main__',alter_sys=True)

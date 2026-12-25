"""Run the disjoint boundary extension in isolation from the completed searches."""
import runpy
import sys
from . import ROOT


def paths():
    import scripts.search.selection6 as config
    config.BATCH = 'selection6_edge_20261223'
    config.OUT = ROOT/'results'/config.BATCH
    config.SAMPLES = ROOT/'data'/config.BATCH
    config.CAT = config.CAT/'edge'
    return config.OUT


if __name__=='__main__':
    if len(sys.argv)<2 or sys.argv[1] not in {
            'edge_targets','survey','diagnose','review','flags','other_nss','follow','imaging',
            'dynamics','prf','pixels','edge_audit','edge_catalog'}:
        raise SystemExit('Specify a supported command')
    paths()
    name = sys.argv.pop(1)
    runpy.run_module(__package__+'.'+name,run_name='__main__',alter_sys=True)

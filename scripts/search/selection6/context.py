"""Run the Selection 6 supplement in a fresh process, keeping the frozen survey intact."""
import sys
import runpy
from . import ROOT


def paths():
    import scripts.search.selection6 as config
    # Inputs, archive clients and thresholds are shared. Only output paths change.
    config.BATCH = 'selection6_supplement_20261223'
    config.OUT = ROOT/'results'/config.BATCH
    config.SAMPLES = ROOT/'data'/config.BATCH
    return config.OUT


if __name__=='__main__':
    if len(sys.argv)<2 or sys.argv[1] not in {
            'extra','extra_targets','survey','diagnose','review','flags','other_nss','follow',
            'imaging','prf','dynamics','audit','compare','pixels','forecast','injections'}:
        raise SystemExit('Run with an explicit survey or follow-up module')
    paths()
    name=sys.argv.pop(1)
    runpy.run_module(__package__+'.'+name,run_name='__main__',alter_sys=True)

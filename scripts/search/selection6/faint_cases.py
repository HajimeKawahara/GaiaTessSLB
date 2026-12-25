"""Use the same repeat-visit checks with the separate faint directories."""
import runpy
import sys

if __name__=='__main__':
    if len(sys.argv)<2 or sys.argv[1] not in {'repeat_objects'}:
        raise SystemExit('Specify repeat_objects')
    from .faint_context import paths
    paths()
    from .faint_checks import activate
    activate()
    name = sys.argv.pop(1)
    runpy.run_module(__package__+'.'+name,run_name='__main__',alter_sys=True)

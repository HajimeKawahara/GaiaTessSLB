"""Apply the same follow-up checks as the other disjoint extension."""
import argparse
from . import CAT
from .faint_catalog import run


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    assert CAT.name=='edge'
    run(cli.parse_args().smoke)

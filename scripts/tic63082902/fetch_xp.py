"""Check source association and calibrated mean XP spectra in the public Gaia archive."""

from urllib.parse import urlencode
from . import SID, RA, DEC, RAW
from .fetch import get
from astropy.table import Table


def retrieve():
    base = "https://gea.esac.esa.int/"
    adql = f"""SELECT source_id,ra,dec,pmra,pmdec,phot_g_mean_mag,has_xp_sampled
      FROM gaiadr3.gaia_source WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{RA},{DEC},0.001))"""
    name = get(
        "dr3_xp.csv",
        base
        + "tap-server/tap/sync?"
        + urlencode(dict(REQUEST="doQuery", LANG="ADQL", FORMAT="csv", QUERY=adql)),
    )
    t = Table.read(RAW / name, format="ascii.csv")
    assert len(t) == 1 and str(t["source_id"][0]) == SID
    for rel in [3]:
        params = dict(
            ID=SID,
            RELEASE=f"Gaia DR{rel}",
            RETRIEVAL_TYPE="XP_SAMPLED",
            LINKING_PARAMETER="SOURCE_ID",
            FORMAT="VOTABLE",
            DATA_STRUCTURE="DATAMODEL_GAIA",
        )
        print(
            get(f"dr{rel}_xp.vot", base + "data-server/data?" + urlencode(params)),
            flush=True,
        )


if __name__ == "__main__":
    retrieve()

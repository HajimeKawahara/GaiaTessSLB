"""Look up public CAOM observations near the target for a GALEX clock check."""

import json
from .fetch import get
from urllib.parse import urlencode
from . import RAW, RA, DEC


def main():
    request = dict(
        service="Mast.Caom.Cone",
        params=dict(ra=RA, dec=DEC, radius=0.002),
        format="json",
        pagesize=3000,
        page=1,
    )
    key = get(
        "mast/galex_cone.json",
        "https://mast.stsci.edu/api/v0/invoke?"
        + urlencode(dict(request=json.dumps(request))),
    )
    items = json.loads((RAW / key).read_text())
    assert items["status"] == "COMPLETE"
    for e in items["data"]:
        if e["obs_collection"] == "GALEX":
            print(
                *(
                    e.get(k)
                    for k in (
                        "obsid",
                        "obs_id",
                        "t_min",
                        "t_max",
                        "t_exptime",
                        "filters",
                        "target_name",
                    )
                )
            )


if __name__ == "__main__":
    main()

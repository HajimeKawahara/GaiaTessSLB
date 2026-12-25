"""Select the public OpenOrbit v2.4 rows to enrich with DR4 APs and NSS membership."""
import csv
import io
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import numpy as np
from astropy.io import fits
from astropy.table import Table
import requests

from . import CONTROL, FITS, OUT, RAW, ROOT, dump, load, sha

TAP = "https://gea.esac.esa.int/tap-server/tap/sync"
ARC = OUT / "archive"
REFERENCE = "https://caltech.box.com/s/m90be6hpsjypknrwswkfvw2npiqfotc3"
DIGEST = "c57891ee4b803721f54d1a0fa8320c663c01aaa30d0c72f3e0c9ec40a1b8ade8"
QUERY = """SELECT u.source_id,g.ref_epoch,
x.mass_flame,x.mass_flame_lower,x.mass_flame_upper,
x.radius_flame,x.radius_flame_lower,x.radius_flame_upper,
n.solution_type,n.period,n.period_error,n.inclination,n.inclination_error,
n.eccentricity,n.semi_amplitude_primary,n.significance,n.gof,
n.t_periastron,n.arg_periastron,
v.solution_type AS supp_type,v.period AS supp_period,v.period_error AS supp_period_error,
a.solution_type AS acc_type,aa.solution_type AS acc_supp_type,
m.solution_type AS multiple_type,mm.solution_type AS multiple_supp_type
FROM tap_upload.sel AS u
LEFT OUTER JOIN gaiadr4.gaia_source AS g ON u.source_id=g.source_id
LEFT OUTER JOIN gaiadr4.ap_xp AS x ON u.source_id=x.source_id
LEFT OUTER JOIN gaiadr4.nss_two_body_orbit AS n ON n.source_id=u.source_id
LEFT OUTER JOIN gaiadr4.nss_two_body_orbit_supp AS v ON v.source_id=u.source_id
LEFT OUTER JOIN gaiadr4.nss_acceleration_astro AS a ON a.source_id=u.source_id
LEFT OUTER JOIN gaiadr4.nss_acceleration_astro_supp AS aa ON aa.source_id=u.source_id
LEFT OUTER JOIN gaiadr4.nss_multiple_orbits AS m ON m.source_id=u.source_id
LEFT OUTER JOIN gaiadr4.nss_multiple_orbits_supp AS mm ON mm.source_id=u.source_id"""


def parent(d):
    """Over-inclusive query mask. Membership in NSS is never required."""
    p, g = d['period_days'], d['phot_g_mean_mag']
    i, s = abs(d['inclination_deg']-90), d['sigma_inclination_deg']
    edge = (i < 10) & (s < 5)
    broad = (i < 20) & (s < 10) & (d['parallax_over_error'] > 10) & (d['a0_over_error'] > 10)
    near = (i < 10) & (s < 10)
    bright = (g < 14) & (broad | (edge & (p <= 1000)) | (near & (p < 50)))
    faint = (g >= 14) & (p <= 1000) & ((near & (p < 50)) |
             ((i < 5) & (s < 5) & (d['mass_function_msun'] > .02)))
    return (bright | faint) & (p >= .5) & (p < 3000) & (d['logg'] >= 3.5)


def query(keys, name):
    stub = ARC / name
    path, meta = stub.with_suffix(".csv"), stub.with_suffix(".json")
    ids = set(map(str, keys))
    if meta.exists():
        old = load(meta)
        if old.get('split'):
            mid = len(keys)//2
            return query(keys[:mid],name+"a") + query(keys[mid:],name+"b")
        assert old["query"] == QUERY and sha(path) == old["sha256"]
        with path.open() as stream:
            assert {r['source_id'] for r in csv.DictReader(stream)} == ids
        return [old]
    if len(keys)>5000:
        dump(meta, dict(split=True,reason="Bound per-query time for anonymous TAP"))
        mid=len(keys)//2
        return query(keys[:mid],name+"a") + query(keys[mid:],name+"b")
    table = Table({'source_id': np.asarray(keys, dtype=np.int64)})
    b = io.BytesIO()
    table.write(b, format='votable', tabledata_format='tabledata')
    data = dict(REQUEST='doQuery', LANG='ADQL', FORMAT='csv', QUERY=QUERY,
                UPLOAD='sel,param:sel', MAXREC=50000)
    utc = datetime.now(timezone.utc).isoformat()
    print("TAP", name, len(keys), utc, flush=True)
    for attempt in range(2):
        try:
            r = requests.post(TAP, data=data, files={'sel':('sel.xml', b.getvalue(),
                              'application/x-votable+xml')}, timeout=(30, 300))
            if r.status_code == 400:
                raise RuntimeError(r.text[-500:])
            r.raise_for_status()
            rows = list(csv.DictReader(io.StringIO(r.content.decode('utf-8-sig'))))
            if len(rows) >= 50000:
                break
            if (not rows or any(None in row or None in row.values() for row in rows)
                    or {row['source_id'] for row in rows} != ids):
                raise RuntimeError("TAP row mismatch: got " + str(len(rows)) + " rows. " + r.text[-170:])
            epochs = {row['ref_epoch'] for row in rows}
            if epochs != {'2017.5'}:
                raise RuntimeError("Unexpected Gaia ref_epoch " + str(epochs))
            path.write_bytes(r.content)
            record = dict(name=name, query=QUERY, requested_utc=utc, endpoint=TAP,
                          rows=len(rows), sources=len(ids), sha256=sha(path))
            dump(meta, record)
            print("TAP complete", name, len(rows), len(ids), flush=True)
            return [record]
        except (requests.RequestException, RuntimeError, ValueError, csv.Error, KeyError) as exc:
            print("TAP retry", name, attempt+1, str(exc)[:200], flush=True)
            if attempt < 1:
                time.sleep(15*(attempt+1))
    if len(keys) < 500:
        raise RuntimeError("Failed TAP group " + name)
    dump(meta, dict(split=True))
    mid = len(keys)//2
    return query(keys[:mid],name+"a") + query(keys[mid:],name+"b")


def run():
    ARC.mkdir(exist_ok=True,parents=True)
    sums = {line.split()[1]:line.split()[0] for line in (RAW/"SHA256SUMS.txt").read_text().splitlines()}
    for file in [FITS, RAW/"README.txt", RAW/"columns.csv", RAW/"covariance_precision.csv",
                 RAW/"OpenOrbit_BH_candidates.csv", RAW/"read_openorbit.py"]:
        assert sha(file) == sums[file.name]
    assert FITS.stat().st_size == 5214430080 and sums[FITS.name] == DIGEST
    with fits.open(FITS, memmap=True) as hdus:
        d = hdus[1].data
        sid = d['source_id'].astype(np.int64)
        assert len(sid) == 4141690 and np.all(np.diff(sid) > 0)
        assert np.count_nonzero(d['flag_bits'] == 0) == 3670350
        mask = parent(d)
        keys = sid[mask]
        assert set(CONTROL) <= set(keys)
        print('parent', len(keys), 'G<14', sum(d['phot_g_mean_mag'][mask]<14), flush=True)
        np.save(OUT/"rows.npy", np.flatnonzero(mask))
        # Short-period batches first for a separate check on the repeated-pulse method.
        order = np.argsort(d['period_days'][mask] >= 50, kind='stable')
        keys = keys[order]
    groups = [(keys[i:i+20000], f"group{i//20000:03d}") for i in range(0,len(keys),20000)]
    with ThreadPoolExecutor(2) as pool:
        records = [r for v in pool.map(lambda t:query(*t),groups) for r in v]
    assert len(keys) == sum(v["sources"] for v in records)
    info = dict(doi="10.48550/arXiv.2612.30798", catalogue="OpenOrbit v2.4", url=REFERENCE,
                filename=str(FITS.relative_to(ROOT)), fits_sha256=DIGEST, catalogue_rows=len(sid),
                unflagged=3670350, tap_sources=len(keys), tap_rows=sum(v["rows"] for v in records),
                row_index_sha256=sha(OUT/"rows.npy"), query=QUERY,
                responses={r["name"]:r["sha256"] for r in records})
    dump(OUT/"archive.json", info)
    print('DR4 enrichment finished',len(keys), info['tap_rows'])


if __name__ == '__main__':
    run()

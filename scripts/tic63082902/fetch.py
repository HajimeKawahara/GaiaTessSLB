"""Acquire the public archive inputs. Run separately before the offline analysis."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import time
from urllib.parse import urlencode
from zipfile import ZipFile

from astropy.table import Table
from scripts.common import archive as a
from scripts.fitting import fetch_candidate_epochs as ep
from scripts.search import download_lcs as lc
from . import RAW, SID, TIC, RA, DEC, SECTORS

BASE = "https://mast.stsci.edu/tesscut/api/v0.1/"
POS = f"ra={RA}&dec={DEC}"
IBE = "https://irsa.ipac.caltech.edu/ibe/"
ATLAS = "twomass/allsky/allsky/"


def get(name, url):
    dst = RAW / name
    rec = dst.with_name(dst.name + ".request.json")
    if rec.exists() and dst.is_file():
        old = json.loads(rec.read_text())
        if old["url"] == url and old["sha256"] == hashlib.sha256(dst.read_bytes()).hexdigest():
            return name
    tmp = dst.with_name(dst.name + ".partial")
    res = a.http(url, tmp, max_time=240)
    if res['http_status'] != "200" or res['curl_exit'] or tmp.stat().st_size < 10:
        raise RuntimeError(res)
    if name.endswith(".zip"):
        with ZipFile(tmp) as z:
            assert len(z.namelist()) == 1 and z.testzip() is None
    tmp.replace(dst)
    res.update(sha256=hashlib.sha256(dst.read_bytes()).hexdigest(),
               utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    rec.write_text(json.dumps(res, indent=2) + "\n")
    return name


def retrieve():
    pos = f"{RA},{DEC}"
    circle = f"CIRCLE('ICRS',{pos},0.05)"
    nt = f"""SELECT source_id,ra,dec,ref_epoch,pmra,pmdec,phot_g_mean_mag,phot_bp_mean_mag,
    phot_rp_mean_mag,DISTANCE(POINT('ICRS',ra,dec),POINT('ICRS',{pos})) AS separation_deg
    FROM gaiadr4.gaia_source WHERE 1=CONTAINS(POINT('ICRS',ra,dec),{circle}) ORDER BY separation_deg"""
    jobs = [(a.tap, x, f"SELECT * FROM gaiadr4.{x} WHERE source_id={SID}") for x in
            ("nss_two_body_orbit", "gaia_source", "ap_xp", "all_source_flags")]
    jobs += [(a.tap, "neighbors", nt),
             (ep.fetch, "epoch_rv", "EPOCH_PARAMETERS_RVS_SINGLE", "CSV"),
             (ep.fetch, "epoch_astrometry", "EPOCH_ASTROMETRY", "VOTABLE"),
             (a.mast, "tic", "Mast.Catalogs.Filtered.Tic",
              dict(columns="*", filters=[dict(paramName="ID", values=[TIC])])),
             (a.mast, "obs", "Mast.Caom.Filtered", dict(columns="*", filters=[
                 dict(paramName="target_name", values=[TIC, "TIC "+TIC])])),
             (get, "galex.xml", "https://vizier.cfa.harvard.edu/viz-bin/votable?"+urlencode({
                 "-source":"II/335/galex_ais", "-c":f"{RA} {DEC}", "-c.rs":60,
                 "-out.all":"", "-out.add":"_r", "-out.max":10000})),
             (get, "s1751.zip", BASE+"astrocut?"+POS+"&x=15&y=15&units=px&sector=1751"),
             (get, "ztf.csv", "https://irsa.ipac.caltech.edu/cgi-bin/ZTF/nph_light_curves?"+urlencode({
                 "POS":f"CIRCLE {RA} {DEC} 0.0005", "FORMAT":"csv", "BAD_CATFLAGS_MASK":32768})),
             (get, "sectors.json", BASE+"sector?"+POS),
             (get, "overlap.tbl", IBE+"search/"+ATLAS.rstrip("/")+"?"+urlencode(dict(POS=pos,SIZE=.12))),
             (get, "motherway.pdf", "https://arxiv.org/pdf/2601.14378v2")]
    for s in SECTORS:
        jobs.append((get, f"s{s}.zip", BASE+"astrocut?"+POS+f"&x=15&y=15&units=px&sector={s}"))
    for key in ("EPOCH_PHOTOMETRY",):
        jobs.append((get, key+".vot", "https://gea.esac.esa.int/data-server/data?"+urlencode(dict(
            ID=SID, RELEASE="Gaia DR4", RETRIEVAL_TYPE=key, LINKING_PARAMETER="SOURCE_ID",
            FORMAT="VOTABLE", DATA_STRUCTURE="DATAMODEL_GAIA"))))
    for t in range(3750,5250,250):
        name = f"ckp00_{t}.fits"
        jobs.append((get, name, "https://ssb.stsci.edu/trds/grid/ck04models/ckp00/"+name))
    for band in ("FUV", "NUV"):
        jobs.append((get, band+".xml", "https://svo2.cab.inta-csic.es/theory/fps/fps.php?ID=GALEX/GALEX."+band))
    yield jobs
    jobs = []
    if (RAW/"mast/obs.json").exists():
        obs = json.loads((RAW/"mast/obs.json").read_text())["data"]
        for o in obs:
            print(o["provenance_name"],o["sequence_number"],o["dataURL"])
            if o["provenance_name"] in ("SPOC", "TESS-SPOC", "QLP", "TARS") and o["dataURL"].endswith("lc.fits"):
                jobs.append((lc.download, dict(uri=o["dataURL"],tic_id=int(TIC),sector=o["sequence_number"])))
    yield jobs
    if (RAW/"overlap.tbl").exists():
        tab=Table.read(RAW/"overlap.tbl", format="ascii.ipac")
        yield [(get, "atlas/"+str(row["fname"]), IBE+"data/"+ATLAS+str(row["ordate"])+str(row["hemisphere"])+
                f'/s{int(row["scanno"]):03d}/image/'+str(row["fname"])) for row in tab if row["filter"]=="j"]


def main():
    RAW.mkdir(exist_ok=True,parents=True)
    a.RAW = lc.RAW = ep.OUT = ep.RAWOUT = RAW
    ep.SID = SID
    failures = []
    with ThreadPoolExecutor(4) as pool:
        for group in retrieve():
            futures = {pool.submit(j[0], *j[1:]): str(j[1]) for j in group}
            for f in as_completed(futures):
                try:
                    obj = f.result()
                    if isinstance(obj,dict) and not obj.get("complete",True):
                        raise RuntimeError(obj.get('error'))
                    print("OK", futures[f], flush=True)
                except Exception as err:
                    print("FAILED", futures[f],str(err)[:350],flush=True)
                    failures.append(futures[f])
    if all((RAW/(key+".ecsv")).is_file() for key in ("epoch_rv","epoch_astrometry")):
        ep.summarize()
        path=RAW/"epoch_data_summary.json"
        obj=json.loads(path.read_text())
        assert obj["source_id"] == SID
        obj["tic_id"]=TIC
        path.write_text(json.dumps(obj,indent=2)+"\n")
    if failures:
        raise RuntimeError(failures)


if __name__ == "__main__":
    main()

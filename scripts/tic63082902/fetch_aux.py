"""Auxiliary public measurements for the asteroid, rotation and radius checks."""
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlencode

from .fetch import get
from . import RA,DEC


def main():
    params=dict(format="json",COMMAND="'71543;'",CENTER="'@-95'",OBJ_DATA="NO",
                EPHEM_TYPE="OBSERVER",QUANTITIES="'1,9'",REF_SYSTEM="ICRF",ANG_FORMAT="DEG",
                CSV_FORMAT="YES",EXTRA_PREC="YES",TIME_DIGITS="SECONDS",
                START_TIME="'2021-12-12 05:00'",STOP_TIME="'2021-12-13 08:00'",STEP_SIZE="'5 m'")
    jobs={"asteroid.json":"https://ssd.jpl.nasa.gov/api/horizons.api?"+urlencode(params)}
    for name,cat in (("guv","II/335/galex_ais"),("uvot","II/339/uvotssc1"),
                     ("galex_mis","II/312/mis"),("xmmom","II/370/xmmom51s")):
        jobs[name+".xml"]="https://vizier.cfa.harvard.edu/viz-bin/votable?"+urlencode({
            "-source":cat,"-c":f"{RA} {DEC}","-c.rs":12,"-out":"**","-out.add":"_r"})
    for temp in range(3750,5250,250):
        name=f"ckm05_{temp}.fits"
        jobs[name]="https://ssb.stsci.edu/trds/grid/ck04models/ckm05/"+name
    for band in ("g","r","i"):
        jobs["ztf_"+band+".xml"]="https://svo2.cab.inta-csic.es/theory/fps/fps.php?ID=Palomar/ZTF."+band
    with ThreadPoolExecutor(3) as pool:
        futures=[pool.submit(get,*j) for j in jobs.items()]
        for f in futures:
            print(f.result(),flush=True)


if __name__=="__main__":
    main()

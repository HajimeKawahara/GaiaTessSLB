"""Stage the four bracketing STScI PRFs per detector for offline use."""
import json
from zipfile import ZipFile
from astropy.io import fits
from astropy.wcs import WCS
from scripts.pixels import inspect_382044802_pixels as pix
from . import RA, DEC, RAW, SECTORS


def main():
    pix.RAW = RAW
    for s in (*SECTORS, 1751):
        if not (RAW/f"s{s}.zip").exists():
            continue
        with ZipFile(RAW/f"s{s}.zip") as z, z.open(z.namelist()[0]) as f, fits.open(f) as h:
            hdr = h[1].header
            coord = WCS(h[2].header).world_to_pixel_values(RA,DEC)
            cam, ccd = hdr["CAMERA"], hdr["CCD"]
            _, refs, _ = pix.get_prf(cam, ccd, s, hdr["1CRV4P"]+coord[0], hdr["2CRV4P"]+coord[1])
            print(s,cam,ccd,coord,len(refs),flush=True)
            (RAW/f"prf{s}.json").write_text(json.dumps(refs,indent=2)+"\n")


if __name__ == "__main__":
    main()

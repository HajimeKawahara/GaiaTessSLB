"""Read TESScut images and pair them with the target coordinates."""
from inspect_lc import *
from zipfile import ZipFile
from astropy.wcs import WCS
sectors=[6,7,33,34,87,108,109,110]
def cube(s):
    with ZipFile(f'raw/s{s}.zip') as z, z.open(z.namelist()[0]) as f, fits.open(f) as h:
        d=h[1].data
        hdr=h[1].header
        assert hdr['SECTOR']==s
        wcs=WCS(h[2].header)
        xy=np.array(wcs.world_to_pixel_values(float(nss['ra']),float(nss['dec'])))
        good=(d['QUALITY']==0)&np.isfinite(d['TIME'])&np.isfinite(d['FLUX']).all((1,2))
        return d['TIME'][good].astype(float),d['FLUX'][good].astype(float),d['FLUX_ERR'][good].astype(float),xy,wcs,hdr
def detector(xy,h):
    return h['CAMERA'],h['CCD'],h['1CRV4P']+xy[0],h['2CRV4P']+xy[1]
if __name__=='__main__':
    import sys
    for s in sectors:
        t,a,err,xy,w,h=cube(s)
        print(s,len(t),t[[0,-1]],xy,detector(xy,h),np.nanmedian(err),h['TIMEDEL'])
        if 'prf' in sys.argv:
            from scripts.pixels.inspect_prf_centroids import fetch_prf
            import json
            Path(f'raw/prf{s}.json').write_text(json.dumps(fetch_prf(*detector(xy,h)),indent=2))

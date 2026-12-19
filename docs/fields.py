"""Cache observed 2MASS J fields for the objects in the pulse catalog."""
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlencode
import time

from astropy.io import fits
from astropy.wcs import WCS
from scripts.common.archive import http
from targets import CACHE, stars


def field_url(star):
    params = dict(hips='CDS/P/2MASS/J', width=320, height=320, fov='0.088888889',
                  projection='TAN', coordsys='icrs', ra=star['ra'], dec=star['dec'], format='fits')
    return 'https://alasky.cds.unistra.fr/hips-image-services/hips2fits?' + urlencode(params)


def field(item):
    tic, star = item
    path = CACHE/'fields'/f'{tic}.fits'
    for attempt in range(3):
        try:
            # A cancelled transfer can leave a valid FITS header but an incomplete 320 × 320 image.
            if not path.exists() or path.stat().st_size < 320*320*4+2880 or attempt:
                time.sleep(.55 + 2*attempt)
                reply = http(field_url(star), path, max_time=45)
                if reply['http_status'] != '200':
                    raise ValueError(reply['http_status'])
            with fits.open(path) as hdus:
                header = hdus[0].header
                assert hdus[0].data.shape == (320,320)
            assert header['NAXIS1'] == header['NAXIS2'] == 320
            x, y = WCS(header).world_to_pixel_values(float(star['ra']), float(star['dec']))
            assert abs(x-159.5) < 1 and abs(y-159.5) < 1
            return tic, True
        except Exception as error:
            if attempt==2:
                print(tic, str(error)[:100],flush=True)
    return tic, False


if __name__ == '__main__':
    with ThreadPoolExecutor(3) as pool:
        print('2MASS fields', sum(ok for _, ok in pool.map(field, stars().items())),flush=True)

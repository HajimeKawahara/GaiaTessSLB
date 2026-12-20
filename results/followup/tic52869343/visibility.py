"""Approximate altitudes around the predicted geocentric event."""
from astropy.time import Time
from astropy.coordinates import SkyCoord,AltAz,EarthLocation,get_sun
from astropy.utils import iers
iers.conf.auto_download=False
iers.conf.auto_max_age=None
from astropy import units as u
import numpy as np
import pandas as pd
t=Time(pd.read_csv('predictions.csv').loc[1,'median_utc'])+np.arange(-3,4)*u.hour
for lon,lat in [(139.7,35.7),(127.7,26.2),(116,-31.95),(149.1,-31.3)]:
    ref=AltAz(obstime=t,location=EarthLocation.from_geodetic(lon,lat))
    print(lon,lat,'target',np.round(SkyCoord(102.073642*u.deg,-33.017858*u.deg).transform_to(ref).alt.deg,1),'sun',np.round(get_sun(t).transform_to(ref).alt.deg,1))

from pathlib import Path
import csv
import numpy as np
from astropy.io import fits
from astropy.time import Time
def read(name):
    return next(csv.DictReader(open('raw/'+name+'.csv')))
nss=read('nss_two_body_orbit')
p=float(nss['period'])*(1-1.550519768e-8)
e=float(nss['eccentricity'])
w=np.deg2rad(float(nss['arg_periastron']))
per=Time(2457936.875+float(nss['t_periastron']),format='jd',scale='tcb').tdb.jd-2457000
def center(kind):
    v=np.pi/2-w+kind*np.pi
    E=2*np.arctan2(np.sqrt(1-e)*np.sin(v/2),np.sqrt(1+e)*np.cos(v/2))
    return per+p*(E-e*np.sin(E))/(2*np.pi)
t0,t1=center(0),center(1)
def data():
    for path in sorted(Path('raw/lightcurves').glob('*.fits')):
        d=fits.getdata(path)
        s=fits.getheader(path)['SECTOR']
        if 'QUALITY' in d.names:d=d[d['QUALITY']==0]
        for col in ['SAP_FLUX','KSPSAP_FLUX','DET_FLUX','FLUX']:
            if col not in d.names:continue
            ok=np.isfinite(d[col])
            t,y=d['TIME'][ok],d[col][ok].astype(float)
            yield s,col,t,(y/np.median(y)-1)*1e6
if __name__=='__main__':
    print(t0,t1,p,1.036149e-7 * 62.60625**3 * p * (1-e**2)**1.5)
    print({k:v for k,v in read('ap_xp').items() if 'flame' in k})
    print(fits.getdata(next(Path('raw/lightcurves').glob('*qlp*s0087*fits'))).names)
    for s,col,t,y in data():
        print(s,col,len(t),'minmax',np.round([y.min(),y.max()]))
        for kind,x in enumerate([t0,t1]):
            for c in x+p*np.arange(20,180):
                if c<t.min()-.1 or c>t.max()+.1:continue
                dt=t-c
                amp=[]
                for off in np.arange(-.4,.41,.08):
                    m=abs(dt-off)<.08
                    amp.append(np.mean(y[m]) if m.any() else np.nan)
                print('ps'[kind],round(c,4),np.sum(abs(dt)<.08),np.round(amp))

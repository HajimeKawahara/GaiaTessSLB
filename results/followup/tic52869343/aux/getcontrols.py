from acquire import *
from astropy.coordinates import SkyCoord
import pandas as pd
import numpy as np
def select():
    t=pd.read_csv(R/'twins.csv')
    t['sep']=SkyCoord(ra,dec,unit='deg').separation(SkyCoord(t.ra.to_numpy(),t.dec.to_numpy(),unit='deg')).deg
    return t[(t.phot_g_mean_mag.between(12.8,13.35))&(abs(t.bp_rp-.898)<.2)&(t.ruwe<1.25)&(t.blended==0)&(t.sep<1.5)&(t.phot_variable_flag=='NON_VARIABLE')].sort_values('sep')
def url(sources):
    return dl('EPOCH_PHOTOMETRY').replace(sid,','.join(map(str,sources)))
if __name__=='__main__':
    t=select()
    print(len(t))
    jobs={f'ctrl_{i}.dat':url(t.source_id.to_numpy()[i:i+50]) for i in range(0,len(t),50)}
    run(jobs,2)

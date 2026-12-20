"""Check the earliest TESS events in public reductions of the same exposures."""
from pathlib import Path
import json,sys
import numpy as np
import pandas as pd
from astropy.io import fits
from scripts.common.pulse_search import robust_sigma,template
H=Path(__file__).resolve().parent
R=H/'raw'
def readings():
    rows=json.load(open(R/'mastcaom.json'))['data']
    index={str(row['obsid']):row for row in rows}
    for row in json.load(open(R/'mastproducts.json'))['data']:
        source=index[str(row['obsID'])]
        path=R/row['dataURI'].split('/')[-1]
        assert path.stat().st_size==row['size']
        name=source['provenance_name']
        d=fits.getdata(path,1)
        if name=='TGLC':
            t=d['time']
            cols=['psf_flux','cal_psf_flux','aperture_flux','cal_aper_flux']
            good=(d['TESS_flags']==0)&(d['TGLC_flags']==0)
        if name=='T16':
            t=d['TMID_BJD']
            cols=[p+str(n) for p in ['IRM','TFA'] for n in (1,2,3)]
            good=np.ones(len(t),bool)
        if name=='TASOC':
            t=d['TIME']
            good=(d['QUALITY']==0)&(d['PIXEL_QUALITY']==0)
            cols=['FLUX_RAW','FLUX_CORR'] if 'cbv-lc' in path.name else ['FLUX_CORR']
        if name=='GSFC-ELEANOR-LITE':
            t=d['TIME']
            cols=['RAW_FLUX','CORR_FLUX','PCA_FLUX']
            good=d['QUALITY']==0
        for col in cols:
            data=d[col].astype(float)
            use=good&np.isfinite(data+t)
            y=data[use]
            if len(y)<100:continue
            if name=='T16':y=10**(-.4*(y-np.median(y)))
            if not (name=='TASOC' and col=='FLUX_CORR'):y=1e6*(y/np.median(y)-1.)
            clip=np.abs(y-np.median(y))<8*robust_sigma(y)
            column=col if name!='TASOC' else path.name.split('_')[-1][:3]+'_'+col
            yield int(source['target_name']),int(source['sequence_number']),name,column,t[use][clip],y[clip]
    for sector in (6,7):
        d=np.load(H.parent/f'lc{sector}.npz')
        yield 52869343,sector,'profile','weighted',d['t'],d['weighted']
def run(out):
    search=json.load(open(H.parent/'search.json'))['periodic']['8']
    rows=[]
    for tic,s,name,col,t,y in readings():
        assert np.all(np.diff(t)>0)
        sd=robust_sigma(np.diff(y))/np.sqrt(2.)
        for j in ([0,1] if s==6 else [2]):
            center=search['center_btjd']+j*search['period_days']
            for span in ([1.,.4] if s==6 else [.4]):
                m=abs(t-center)<span
                x=t[m]-center
                cad=np.median(np.diff(t))
                if sum(abs(x)<.075)<4 or min(sum(x<-.12),sum(x>.12))<7:continue
                z=template(x[:,None]+np.linspace(-.45,.45,10)*cad,0,.15).mean(axis=1)
                X=np.c_[z,np.vander(x,3)]
                a=np.linalg.pinv(X)
                beta=a@y[m]
                rows.append(dict(tic=tic,sector=s,product=name,column=col,cycle=j,span=span,n=len(x),
                            rms_ppm=sd,amp_ppm=beta[0],err_ppm=sd*np.linalg.norm(a[0])))
    df=pd.DataFrame(rows)
    df.to_csv(out/'extra_lc.csv',index=False,float_format='%.9g')
    summary=[]
    for (tic,name,col,span),block in df.groupby(['tic','product','column','span']):
        w=block.err_ppm**-2
        summary.append(dict(tic=tic,product=name,column=col,span=span,windows=len(w),
                         amp_ppm=np.average(block.amp_ppm,weights=w),err_ppm=1./np.sqrt(w.sum())))
    pd.DataFrame(summary).to_csv(out/'extra_stacks.csv',index=False,float_format='%.9g')
if __name__=='__main__':run(Path(sys.argv[1]))

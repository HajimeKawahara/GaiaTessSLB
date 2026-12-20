"""Optical/NIR single-star consistency test with held-out WISE bands."""
from scripts.followup.inspect_382044802_sed import (Photosphere,BANDS,RAW,ROOT,parse_single_table,RegularGridInterpolator,least_squares,extinction)
from inspect_lc import *
import pandas as pd
import json
TIC=json.loads((ROOT/'data/raw/mast/tic_52869343_byid.json').read_text())['data'][0]
gaia=parse_single_table('raw/gaia_dr3.xml').to_table()[0]
assert str(gaia['Source'])==nss['source_id']==TIC['GAIA']
twomass=next(r for r in csv.DictReader(open('raw/twomass.csv')) if r['designation']==TIC['TWOMASS'])
wise=next(r for r in csv.DictReader(open('raw/allwise.csv')) if r['designation']==TIC['ALLWISE'])
phot=[(TIC[k+'mag'],TIC['e_'+k+'mag']) for k in ['B','V']]
phot.extend([(gaia[k+'mag'],1.085736*gaia['e_F'+k]/gaia['F'+k]) for k in ['G','BP','RP']])
phot.extend([(twomass[k+'_m'],twomass[k+'_msigcom']) for k in 'jhk'])
phot.extend([(wise[k+'mpro'],wise[k+'sigmpro'] or np.nan) for k in ['w1','w2','w3','w4']])
mag,err=np.array(phot,float).T
model=Photosphere()
temps=np.arange(5000,7251,250)
arr=[]
for metal in ['ckm05','ckp00']:
    vals=[]
    for t in temps:
        tab=fits.getdata((Path('raw') if t<6000 else RAW)/f'{metal}_{t}.fits',1)
        np.testing.assert_allclose(tab['WAVELENGTH'],model.wave)
        vals.append([tab[k] for k in ['g35','g40','g45']])
    arr.append(vals)
model.interpolator=RegularGridInterpolator(([-.5,0.],temps,[3.5,4.,4.5]),np.array(arr,float))
zp=np.array([r[-1] for r in model.filters])
obs=zp*10**(-.4*mag)
sig=obs*np.hypot(.02,np.log(10)*.4*err)
def prediction(x):return model.predict(x,4.4363,-.045)
def residual(x):return np.r_[((prediction(x)-obs)/sig)[:8],(x[1]-5.821)/.2,(x[2]-.22)/.1]
fit=least_squares(residual,[-20.55,5.82,.22],bounds=([-23,5.,0.],[-18,7.25,.7]),x_scale='jac')
cov=np.linalg.inv(fit.jac.T@fit.jac)
predict=prediction(fit.x)
grad=np.array([(prediction(fit.x+d)-prediction(fit.x-d))/2e-5 for d in np.eye(3)*1e-5])
error=np.sqrt((grad.T@cov@grad).diagonal()+(.02*predict)**2+(obs*err*.4*np.log(10))**2)
frame=pd.DataFrame(dict(band=BANDS,mag=mag,error=err,observed=obs,model=predict,ratio=obs/predict,sigma=(obs-predict)/error))
frame.to_csv('sed.csv',index=False)
print(frame)
radius=10**(.5*fit.x[0])*1000/2.368*3.08567758e18/6.957e10
print(fit.success,fit.x,np.sqrt(cov.diagonal()),radius,radius*np.hypot(np.sqrt(cov[0,0])*np.log(10)/2,.021/2.368),np.sum(fit.fun[:8]**2))
band=parse_single_table(ROOT/'data/raw/wd_model/tess_response.xml').to_table()
w=np.linspace(band['Wavelength'][0],band['Wavelength'][-1],11201)
weight=w*np.interp(w,band['Wavelength'],band['Transmission'])*10**(-.4*fit.x[2]*extinction(w))
spec=model.interpolator([[-.045,5821,4.4363]])[0]
def flux(d):return np.trapezoid(weight*d**5*np.interp(d*w,model.wave,spec),w)
b=62.2/299792.458
d=np.sqrt((1+b)/(1-b))
print('CK04 beaming ppm',5.e5*(flux(d)-flux(1/d))/flux(1.))

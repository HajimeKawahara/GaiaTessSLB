"""Intrinsic prediction with the manuscript orbital and photon-weighting conventions."""
from pathlib import Path
import csv,hashlib,json
import numpy as np
from scripts.followup.slb6_phasecheck import core
ROOT=Path(__file__).resolve().parents[4]
RAW=ROOT/'data/raw'
STEM='tic52869343_phasecurve'
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def save(path,d):
    path.write_text(json.dumps(d,default=lambda x:np.asarray(x).tolist(),allow_nan=False,indent=2)+'\n')
def table(path,rows):
    with path.open('w') as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

class Spectra(core.Spectra):
    def __init__(self,metal=-.045,logg=4.4363,av=.2506965):
        self.temps=np.arange(5000.,7251.,250.)
        tab=core.parse_single_table(RAW/'wd_model/tess_response.xml').to_table()
        w=np.asarray(tab['Wavelength'])
        self.wave=np.linspace(w[0],w[-1],11201)
        self.transmission=np.interp(self.wave,w,np.asarray(tab['Transmission']))
        weight=self.transmission*self.wave*10**(-.4*av*core.extinction(self.wave))
        spectra=[]
        for t in self.temps:
            files=[(Path('raw') if t<6000 else RAW/'candidate_382044802_sed')/f'{ab}_{int(t)}.fits' for ab in ('ckm05','ckp00')]
            grids=[core.fits.getdata(f,1) for f in files]
            self.atmos_wave=np.asarray(grids[0]['WAVELENGTH'],float)
            np.testing.assert_array_equal(self.atmos_wave,grids[1]['WAVELENGTH'])
            a=np.array([[g['g40'],g['g45']] for g in grids],float)
            spectra.append(core.RegularGridInterpolator(([-.5,0.],[4.,4.5]),a)([[metal,logg]])[0])
        def integral(d):
            return np.array([np.trapezoid(weight*d**5*np.interp(d*self.wave,self.atmos_wave,s),self.wave) for s in spectra])
        def numerator(velocity):
            beta=velocity/core.C
            d=np.sqrt((1+beta)/(1-beta))
            return (integral(d)-integral(1/d))/(2*beta)
        self.denominator=integral(1.)
        self.numerator=numerator(62.2)
        self.shift_test=np.max(abs(numerator(43.94608)-self.numerator)/self.denominator)
        self.settings=dict(metallicity=metal,log_g=logg,Av=av,temperatures_K=[5000,7250],velocity_kms=62.2,
            max_coefficient_change_at_43p946_kms=self.shift_test,coefficient_at_5821K=self.coefficient(5821.))

class Prediction(core.Prediction):
    def __init__(self,path):
        with np.load(path) as src:
            self.p={k:src[k][:,None] for k in ['period','lambda0','h','k','cosi','m1','m2','r1','t1','t2','third_light']}
            self.tref=float(src['tref'])
            self.t0=float(src['t0_median'])
            self.period=float(src['period_median'])
            self.t0_draws=src['epoch_btjd'][:,None]
            self.flux_ratio=src['f_tess'][:,None]
            self.mode=str(src['mode'])
            assert len(np.unique(src['indices']))==256 and np.all(np.bincount(src['indices']//(int(src['total'])//4))==64)
            props={k:src[k].tolist() for k in ('total','supported','seed','mode','indices')}
            a,_,_,self.kval=core.geometry(self.p)
            np.testing.assert_allclose(a[:,0],src['a_au'],rtol=1.e-10)
            np.testing.assert_allclose(self.kval[:,0],src['K_kms'],rtol=1.e-10)
        p=self.p
        atm=Spectra()
        self.b1=atm.coefficient(p['t1'])
        self.b1_bb=atm.blackbody(p['t1'][:,0])[:,None]
        self.b2=atm.blackbody(p['t2'][:,0])[:,None]
        ft=self.flux_ratio
        self.amplitude_beam=(self.b1-ft*self.b2*p['m1']/p['m2'])*self.kval/(1+ft)/core.C*1.e6
        self.amplitude_ellip=1.3*p['m2']/p['m1']*(p['r1']*core.RSUN_AU/a)**3*(1-p['cosi']**2)/(1+ft)*1.e6
        self.ab=float(self.amplitude_beam.mean())
        self.ae=float(self.amplitude_ellip.mean())
        self.summary=dict(**props,posterior_sha256=sha(path),orbit_reference_btjd=self.tref,primary_epoch_btjd=self.t0,
            period_days=self.period,ck04=atm.settings,draws=256,alpha_ellip=1.3,beaming_mean_ppm=self.ab,ellipsoidal_mean_ppm=self.ae,
            **{k:core.quantiles(q) for k,q in dict(K_kms=self.kval,coefficient=self.b1,beam_intrinsic_ppm=self.amplitude_beam,
                ellip_intrinsic_ppm=self.amplitude_ellip,primary_blackbody_beam_ppm=self.b1_bb*self.kval/core.C*1e6).items()})
    def intrinsic(self,out):
        phase=np.linspace(0.,1.,1001)
        model=self.curves(self.t0+self.period*phase)
        total=model['beam']+model['ellip']
        lo,hi=np.quantile(total,[.16,.84],axis=1)
        beam=model['beam'].mean(1)
        ellip=model['ellip'].mean(1)
        assert beam[250]>0>beam[750] and ellip[0]<0
        np.testing.assert_allclose(beam+ellip,total.mean(1),atol=1.e-10,rtol=0)
        np.savetxt(out/(STEM+'_intrinsic_curve.csv'),np.c_[phase,total.mean(1),lo,hi,beam,ellip],delimiter=',',
            comments='',header='phase,prediction,lower,upper,beaming,ellipsoidal')
        save(out/'prediction.json',self.summary)
        print('Prediction',self.mode,self.summary['beam_intrinsic_ppm'],self.summary['ellip_intrinsic_ppm'],flush=True)
    def observed(self,t,ex):
        parts=[]
        for i in range(0,len(t),512):
            m=self.curves(t[i:i+512],ex[i:i+512])
            parts.append(np.column_stack([m[k].mean(axis=1) for k in ('beam','ellip')]))
        return np.concatenate(parts)

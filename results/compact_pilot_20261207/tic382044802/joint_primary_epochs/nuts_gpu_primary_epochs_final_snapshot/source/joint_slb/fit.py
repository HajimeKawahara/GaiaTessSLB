"""Joint Gaussian/OU likelihood with analytically marginalized event baselines.

The executable run is a local MAP initialization, not a posterior sampler or
WD confirmation. Gaia is a correlated catalogue-summary approximation.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import minimize
from .data import load_data, BASE
from .model import EPOCH, derived, light_curve, radial_velocity

# Optimization coordinates scale physical quantities; priors are defined in p.
SPECS = {
 'period':(79.60225, .01, 79.,80.2), 'lambda0':(np.pi/2,.01,1.2,1.9),
 'h':(0.,.01,-.10,.10), 'k':(0.,.01,-.10,.10),
 'cosi':(.00135,.005,-.025,.025), 'node':(3.04029,.01,-3.2,6.4),
 'm1':(1.04,.1,.5,1.8), 'r1':(.975,.1,.5,1.8), 't1':(5787.,200.,4000.,7500.),
 'm2':(.623,.05,.400001,1.199999), 't2':(7000.,1000.,3000.01,39999.9),
 'parallax':(8.1428,.02,7.5,8.8), 'gamma':(49.7,1.,40.,60.),
 'q1':(.4,.2,.001,.999), 'q2':(.3,.2,.001,.999),
 'third_light':(.01,.03,0.,.3), 'parallax_bias':(-.05855,.02,-.2,.1),
 'log_rv_jitter':(np.log(.15),1.,-9.,2.),
 'log_phot_jitter':(np.log(1e-4),1.,-16.,-5.),
 'log_red_amp':(np.log(2e-4),1.,-16.,-4.),
 'log_red_tau':(np.log(.15),1.,np.log(.02),np.log(2.))}
KEYS=list(SPECS)


def pack(p):return np.array([(p[k]-SPECS[k][0])/SPECS[k][1] for k in KEYS])
def unpack(x):return {k:float(v*SPECS[k][1]+SPECS[k][0]) for k,v in zip(KEYS,x)}
def initial():return {k:s[0] for k,s in SPECS.items()}


def ou_whiten(time, variance, amp, tau, matrix):
    """O(N) Kalman innovations: C=diag(variance)+amp^2 exp(-|dt|/tau).

    Apply the same linear whitening operator to residual and design columns.
    Return whitened matrix and log determinant, retaining likelihood normalization.
    """
    time=np.asarray(time);out=np.empty_like(matrix);state=np.zeros(matrix.shape[1]);v=amp*amp;logdet=0.
    for i in range(len(time)):
        if i:
            rho=np.exp(-(time[i]-time[i-1])/tau);state*=rho;v=rho*rho*v+amp*amp*(1-rho*rho)
        s=v+variance[i];innovation=matrix[i]-state;out[i]=innovation/np.sqrt(s)
        state+=v/s*innovation;v*=variance[i]/s;logdet+=np.log(s)
    return out,logdet


def phot_loglike(event,p,return_fit=False):
    model=light_curve(event['time'],p,event['exposure'])
    x=event['time']-event['center'];design=model[:,None]*np.column_stack([np.ones(len(x)),x,x*x])
    residual=1+event['flux']-model
    matrix=np.column_stack([residual, .02*design])
    white,ld=ou_whiten(event['time'],event['error']**2+np.exp(2*p['log_phot_jitter']),
                       np.exp(p['log_red_amp']),np.exp(p['log_red_tau']),matrix)
    r=white[:,0];X=white[:,1:];D=np.eye(3)+X.T@X;v=X.T@r;coef=np.linalg.solve(D,v)
    chi=r@r-v@coef;ld+=np.linalg.slogdet(D)[1]
    ll=-.5*(chi+ld+len(x)*np.log(2*np.pi))
    if return_fit:return float(ll),model+design@(.02*coef),float(chi)
    return float(ll)


class JointLikelihood:
    def __init__(self,data,gaia_scale=1.,branch=0,gaia_full=False):
        if gaia_scale<=0:raise ValueError('Use positive Gaia scale or infinity to omit Gaia')
        if branch not in (0,1):raise ValueError('Gaia ambiguity branch must be 0 or 1')
        self.data=data;self.gaia_scale=gaia_scale;self.branch=branch;self.gaia_full=gaia_full
        self.gaia_indices=np.arange(8) if gaia_full else np.array([0,1,2,3,6,7])

    def gaia_prediction(self,p):
        g=self.data['gaia'];d=derived(p)
        if d['beta_g']>=d['B']:raise ValueError('This primary-photocentre branch requires beta_G < B')
        b=self.branch
        return np.array([p['parallax']+p['parallax_bias'],d['photocenter_mas'],np.arccos(p['cosi']),
                         p['node']+b*np.pi,(-1)**b*p['h'],(-1)**b*p['k'],p['period'],
                         p['lambda0']+2*np.pi*(g['reference_btjd']-EPOCH)/p['period']+b*np.pi])

    def components(self,p):
        phot=sum(phot_loglike(e,p) for e in self.data['phot'])
        rv=self.data['rv'];var=rv['error']**2+np.exp(2*p['log_rv_jitter'])
        res=rv['velocity']-radial_velocity(rv['time'],p)
        rvl=-.5*np.sum(res*res/var+np.log(2*np.pi*var))
        gl=0.;gchi=None
        if np.isfinite(self.gaia_scale):
            g=self.data['gaia'];delta=self.gaia_prediction(p)-g['mean']
            for j in (3,7):delta[j]=(delta[j]+np.pi)%(2*np.pi)-np.pi
            ix=self.gaia_indices;delta=delta[ix]
            chol=np.linalg.cholesky(g['cov'][np.ix_(ix,ix)])*self.gaia_scale
            z=solve_triangular(chol,delta,lower=True);gchi=float(z@z)
            gl=-.5*(gchi+2*np.log(np.diag(chol)).sum()+len(z)*np.log(2*np.pi))
        return dict(phot=float(phot),rv=float(rvl),gaia=float(gl),gaia_chi2=gchi,rv_chi2=float(np.sum(res*res/var)))

    def log_likelihood(self,p):
        parts=self.components(p);return parts['phot']+parts['rv']+parts['gaia']

    def log_prior(self,p):
        for k,(_,_,lo,hi) in SPECS.items():
            if not np.isfinite(p[k]) or not lo<=p[k]<=hi:return -np.inf
        if p['h']**2+p['k']**2>=.15**2:return -np.inf
        s=self.data['star']['tic'];g=self.data['gaia']
        # TIC primary estimates have assumed floors; no extra Gaia-FLAME mass prior.
        lp=-.5*((p['m1']-s['mass'])/max(.15*s['mass'],s['e_mass']))**2
        lp-=.5*((p['r1']-s['rad'])/max(.15*s['rad'],s['e_rad']))**2
        lp-=.5*((p['t1']-s['Teff'])/max(200.,s['e_Teff']))**2
        lp-=.5*((p['parallax_bias']-g['parallax_bias_mas'])/.02)**2
        lp-=.5*(p['third_light']/.03)**2
        # Half-normal priors in positive noise amplitudes: include log-coordinate Jacobians.
        for key,scale in [('log_rv_jitter',1.),('log_phot_jitter',.001),('log_red_amp',.002)]:
            lp+=p[key]-.5*(np.exp(p[key])/scale)**2
        # Uniform log T_WD; h,k uniform square => p(e) proportional to e below 0.1, tapering near corners.
        lp-=np.log(p['t2'])
        return float(lp)

    def objective(self,x):
        p=unpack(x);lp=self.log_prior(p)
        if not np.isfinite(lp):return 1e10
        try:return -(lp+self.log_likelihood(p))
        except (ValueError,np.linalg.LinAlgError,FloatingPointError):return 1e10


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--maxiter',type=int,default=200)
    parser.add_argument('--gaia-scale',type=float,default=1.)
    parser.add_argument('--gaia-full',action='store_true',help='Sensitivity: also use linearized Gaia h,k constraints')
    parser.add_argument('--branch',type=int,choices=[0,1],default=0)
    parser.add_argument('--include-other',action='store_true')
    parser.add_argument('--output',default='fit_summary.json')
    parser.add_argument('--start',help='Previous fit_summary.json to continue from')
    args=parser.parse_args();data=load_data(include_other=args.include_other)
    likelihood=JointLikelihood(data,args.gaia_scale,args.branch,args.gaia_full)
    p=initial() if not args.start else json.loads(Path(args.start).read_text())['parameters']
    if not args.start:p['node']=float(data['gaia']['mean'][3]-args.branch*np.pi)
    bounds=[((s[2]-s[0])/s[1],(s[3]-s[0])/s[1]) for s in SPECS.values()]
    counter=[0]
    def callback(x):
        counter[0]+=1
        if counter[0]%20==0:print('Iteration',counter[0],'negative log posterior',likelihood.objective(x),flush=True)
    start_value=likelihood.objective(pack(p));print('Initial negative log posterior',start_value,flush=True)
    fit=minimize(likelihood.objective,pack(p),method='L-BFGS-B',bounds=bounds,callback=callback,
                 options={'maxiter':args.maxiter,'maxls':40,'ftol':1e-10,'gtol':1e-4,'maxfun':40000})
    p=unpack(fit.x);out=BASE/'joint_model';out.mkdir(exist_ok=True)
    result=dict(status='Local MAP initialization; not posterior inference',success=bool(fit.success),message=str(fit.message),
                iterations=int(fit.nit),evaluations=int(fit.nfev),negative_log_posterior=float(fit.fun),initial_negative_log_posterior=float(start_value),
                parameters=p,derived=derived(p),components=likelihood.components(p),gaia_scale=args.gaia_scale if np.isfinite(args.gaia_scale) else None,
                gaia_branch=args.branch,gaia_full=args.gaia_full,photometric_events=len(data['phot']),rv_epochs=len(data['rv']['time']),
                primary_prior='TIC mass/radius with 15% floors; TIC temperature with 200 K floor; approximate independent catalogue priors.',
                baseline_prior='Per-event multiplicative quadratic coefficients N(0,0.02^2), analytically marginalized.',
                caveats=['Blackbody passband fluxes; CO-core thick-H WD grid; no atmosphere uncertainty propagation.',
                         'Gaussian linearized Gaia summary; epoch astrometry is not fitted.',
                         'Gaia Orbital and epoch RVS likelihoods are assumed independent conditional on orbit; calibration correlations unavailable.',
                         'Small-Einstein-radius lens approximation; no exact finite-lens ray tracing.',
                         'Selected event windows only; no global beaming/ellipsoidal/reflection fit.',
                         'Secondary feature is tentative; this local optimum does not establish its astrophysical origin.',
                         'No posterior sampling or convergence across modes claimed.'],
                code_sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in Path('joint_slb').glob('*.py')})
    (out/args.output).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    make_plot(data,p,out/(Path(args.output).stem+'.png'))
    print(json.dumps({k:result[k] for k in ['success','message','parameters','derived','components']},indent=2),flush=True)


def make_plot(data,p,path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(14,4),layout='constrained')
    for e in data['phot']:
        _,prediction,_=phot_loglike(e,p,True);physical=light_curve(e['time'],p,e['exposure'])
        corrected=1+e['flux']-(prediction-physical)
        ax=axes[0 if e['kind']=='primary' else 1];x=e['time']-e['center']
        ax.plot(x,(corrected-1)*1e6,'.',alpha=.15,ms=2)
        ax.plot(x,(physical-1)*1e6,lw=.6,alpha=.6)
    for ax,title in zip(axes[:2],['Primary: lens + WD occultation','Secondary: WD occulted']):
        ax.set(xlim=(-.35,.35),xlabel='Days from window center',ylabel='Relative flux (ppm)',title=title)
    rv=data['rv'];phase=((rv['time']-EPOCH)/p['period'])%1
    axes[2].errorbar(phase,rv['velocity'],yerr=rv['error'],fmt='.',ms=4)
    t=EPOCH+np.linspace(0,1,600)*p['period'];axes[2].plot((t-EPOCH)/p['period'],radial_velocity(t,p))
    axes[2].set(xlabel='Orbital phase',ylabel='RV (km/s)',title='Shared RV orbit')
    fig.suptitle('TIC 272090787: joint model, local MAP initialization')
    fig.savefig(path,dpi=150);plt.close(fig)

if __name__=='__main__':main()

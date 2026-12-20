"""Independent importance check using frozen ensemble-trained proposals."""
from sample import *
from sklearn.mixture import GaussianMixture
from scipy.special import ndtr,logsumexp

def check(case):
    rng=np.random.default_rng(52869346)
    d=np.load(f'{case}_weighted_4000.npz')
    x=d['chain'][200:].reshape(-1,len(d['names']))
    jax_fit.ou_whiten=parallel_ou
    L,names,_,fn=equip(case,15,40)
    knots=np.linspace(-3,3,31)
    ref=np.quantile(x,ndtr(knots),axis=0)
    assert (np.diff(ref,axis=0)>0).all()
    z=np.array([np.interp(col,q,knots) for col,q in zip(x.T,ref.T)]).T
    mix=GaussianMixture(5,random_state=52869346,reg_covar=.005,max_iter=60,tol=.003).fit(z)
    print(case,'trained',mix.converged_,mix.n_iter_,flush=True)
    n=65536
    D=len(names)
    ids=rng.choice(5,size=n,p=mix.weights_)
    b=np.empty((n,D))
    for i in range(5):
        b[ids==i]=rng.multivariate_normal(mix.means_[i],mix.covariances_[i],sum(ids==i))
    # Proposal in transformed space with an affine expansion for heavier tails.
    scale=1.06
    logdensity=mix.score_samples(b)-D*np.log(scale)
    b*=scale
    prop=np.zeros_like(b)
    for i,col in enumerate(b.T):
        idx=np.clip(np.searchsorted(knots,col)-1,0,len(knots)-2)
        slope=(ref[idx+1,i]-ref[idx,i])/(knots[idx+1]-knots[idx])
        prop[:,i]=ref[idx,i]+slope*(col-knots[idx])
        logdensity-=np.log(slope)
    now=time.time()
    y=np.vstack([np.asarray(fn(a)) for a in np.split(prop,n//64)])
    logweight=y[:,0]-logdensity
    weights=np.exp(logweight-logsumexp(logweight))
    print(case,time.time()-now,'accepted',sum(weights>0),'ess',1/(weights@weights),'max',max(weights))
    np.savez(f'{case}_importance.npz',prop=prop,logdensity=logdensity,y=y,weights=weights)
    rows=[]
    for i,k in enumerate(names):
        val=y[:,6] if k=='m2' else prop[:,i]
        idx=np.argsort(val)
        rows.append(['tc_offset' if k=='lambda0' else k,*np.interp([.16,.5,.84],np.cumsum(weights[idx]),val[idx])])
    pd.DataFrame(rows,columns=['parameter','q16','median','q84']).to_csv(case+'_importance.csv',index=False)
if __name__=='__main__':
    for case in ['wd','dark']:check(case)

"""Four independent split ensembles with symmetric differential evolution proposals."""
from sample import *
def run(variant,nsteps,seed,oversample=15,order=40,col='weighted'):
    jax_fit.ou_whiten=parallel_ou
    L,names,unpack,fn=equip(variant,oversample,order,col)
    rng=np.random.default_rng(seed)
    n=64
    now=time.time()
    print(jax.devices(),variant,names,seed,nsteps,oversample,order,col,flush=True)
    x0=[];l0=[]
    while len(x0)<2*n:
        x=start(names,n,rng)
        l=np.asarray(fn(x))
        good=np.isfinite(l[:,0])
        x0.extend(x[good]);l0.extend(l[good])
    X=np.array(x0[:2*n]).reshape(2,n,-1)
    Y=np.array(l0[:2*n]).reshape(2,n,-1)
    scale=np.std(X,axis=(0,1))
    D=len(names)
    kept=[];stats=[];acc=0
    group=np.arange(n)//16*16
    for i in range(1,nsteps+1):
        for h in range(2):
            other=X[1-h]
            a=rng.integers(16,size=n)
            b=(a+rng.integers(1,16,size=n))%16
            diff=other[group+a]-other[group+b]
            mask=rng.random((n,D))<rng.choice([.05,.2,.5,1.],(n,1),p=[.16,.25,.25,.34])
            mask[np.arange(n),rng.integers(D,size=n)]=True
            jump=2.38/np.sqrt(2*mask.sum(axis=1,keepdims=True))
            proposal=X[h]+mask*(jump*diff+1e-4*scale*rng.normal(size=(n,D)))
            vals=np.asarray(fn(proposal))
            take=vals[:,0]-Y[h,:,0]>np.log(rng.random(n))
            X[h,take]=proposal[take];Y[h,take]=vals[take];acc+=sum(take)
        if i%5==0:
            kept.append(X.copy());stats.append(Y.copy())
        if i%250==0 or i==nsteps:
            print(i,round(time.time()-now,1),round(acc/(n*2*i),3),np.round(np.percentile(Y[:,:,0],[0,50,100]),2),
                  np.round(np.mean(X,axis=(0,1)),6),flush=True)
            np.savez(f'{variant}_{col}_{i}.npz',chain=np.array(kept),stats=np.array(stats),names=names,seed=seed,
                     oversample=oversample,order=order,thin=5)
if __name__=='__main__':
    run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]),sys.argv[6])

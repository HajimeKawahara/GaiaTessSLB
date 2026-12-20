"""Independent sector phase rotations of local template likelihood scores."""
from checks import *
from concurrent.futures import ProcessPoolExecutor
n=2048
phase=np.arange(n)*p/n
widths=np.array([.08,.11,.15,.20,.25])
dp=np.linspace(-3,3,43)*float(nss['period_error'])
start=t0+32*p
def grid(s):
    t,y,cad,sigma=curves(s,'weighted')
    points=np.zeros((len(widths),n,2))
    for idx,dt in enumerate(phase):
        for j,c in events(t,start+dt,p):
            a,b=np.searchsorted(t,[c-1,c+1])
            x=t[a:b]-c
            core=x[abs(x)<.14]
            if (len(core)<.6*.28/cad or np.diff(core).max(initial=0)>max(.04,2.5*cad)
                    or min(sum(x<-.25),sum(x>.25))<10):continue
            Q=np.linalg.qr(np.vander(x,3))[0]
            near=abs(x)<.14
            z=template(x[near,None,None]+np.linspace(-.45,.45,10)*cad,0,widths[:,None]/1.).mean(axis=-1)
            k=Q[near].T@z
            points[:,idx,0]+=(z.T@y[a:b][near]-k.T@(Q.T@y[a:b]))/sigma**2
            points[:,idx,1]+=((z*z).sum(axis=0)-(k*k).sum(axis=0))/sigma**2
    return points,round((np.mean(t)-start)/p)
def score(task):
    idx,limit=task
    angles=np.arange(-limit,limit)
    allpeaks=[]
    for iw in range(len(widths)):
        vals=None
        for k in range(8):
            j=(rotations[idx,k,None]+delta[:,k]+limit*0)%n
            # Gather the contiguous phase ranges for all tested periods.
            pp=np.tile(grids[k,iw],(3,1))
            base=np.lib.stride_tricks.sliding_window_view(pp,2*limit,axis=0)
            v=base[j+n-limit]
            if vals is None:vals=v.copy()
            else:vals+=v
        a=vals[:,:,0,:];w=vals[:,:,1,:]
        snr=a/np.sqrt(np.maximum(w,1.e-20))
        allpeaks.append(snr.max(axis=(1,2)))
        if idx.start==0:
            u,v=np.unravel_index(snr[0].argmax(),snr[0].shape)
            print(limit,widths[iw],snr[0,u,v],p+dp[u],start+angles[v]*p/n,a[0,u,v]/w[0,u,v],flush=True)
    return np.max(allpeaks,axis=0)
if __name__=='__main__':
    with ProcessPoolExecutor(8) as pool:res=list(pool.map(grid,sectors))
    grids=np.stack([r[0] for r in res])
    delta=np.rint(dp[:,None]*np.array([r[1] for r in res])*n/p).astype(int)
    rotations=np.random.default_rng(52869343).integers(n,size=(16385,8))
    rotations[0]=0
    with ProcessPoolExecutor(12) as pool:
        for limit,total,block in [(56,16385,32),(1024,2049,4)]:
            peaks=np.concatenate(list(pool.map(score,[(slice(i,min(i+block,total)),limit) for i in range(0,total,block)])))
            print(limit,len(peaks)-1,peaks[0],sum(peaks[1:]>=peaks[0]),np.percentile(peaks[1:],[50,95,99,100]),flush=True)
            np.save(f'rotations{limit}.npy',peaks)

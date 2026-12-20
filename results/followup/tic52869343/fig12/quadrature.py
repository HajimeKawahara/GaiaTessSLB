"""Choose the exposure resolution on pilot samples before fitting."""
from joint import *
L=da.Likelihood(load())
a=L.phot
mask=np.asarray(L.phot_mask)
d=np.load('wd_samples.npz')
idx=np.r_[pd.read_csv('wd_validation.csv').draw.values, np.random.default_rng(52869343).choice(len(d['m2']),50,replace=False),
          np.argsort(d['secondary_depth_ppm'])[-16:]].astype(int)
params={k:d[k][idx] for k in likelihood.KEYS}
def pred(n):
    f=jax.jit(jax.vmap(lambda p:da.light_curve(a['time'],p,a['exposure'],n,40)))
    return np.concatenate([np.asarray(f({k:v[i:i+2] for k,v in params.items()}))[:,mask] for i in range(0,len(idx),2)])
print(jax.devices(), np.unique(np.round(np.asarray(a['exposure'])[mask]*1440,2)), flush=True)
ref=pred(121)
for n in [15,31,41,51,61]:
    off=pred(n)-ref
    print(n,'max ppm by draw',np.percentile(np.max(abs(off),1)*1e6,[50,90,99,100]),'first 13',abs(off[:13]).max()*1e6,'max weighted',np.sum((off/np.asarray(a['error'])[mask])**2,1).max(),flush=True)

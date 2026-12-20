"""Compute predictive bands and stage a diagnostic figure for TIC 52869343."""
from joint import *
from slb5_epochs.analyze import batch

def display():
    d=np.load('wd_samples.npz')
    idx=np.arange(len(d['period'])).reshape(*d['shape'][:2],4,16).transpose(2,0,1,3).reshape(4,-1)
    rng=np.random.default_rng(52869343)
    chosen=np.concatenate([rng.choice(i,128,replace=False) for i in idx])
    q={k:d[k][chosen] for k in likelihood.KEYS}
    phase=np.linspace(0,1,301)
    grid=np.linspace(-.33,.33,301)
    t0=np.median(d['epoch_btjd']+90*d['period'])
    period=np.median(d['period'])
    def forecast(q):
        time=t0+jnp.concatenate([jnp.asarray(grid),.5*period+jnp.asarray(grid)])
        curves=(da.light_curve(time,q,1/144,15,40)-1)*1e6
        return dict(primary=curves[:len(grid)],secondary=curves[len(grid):],
                    RV=model.radial_velocity(t0+jnp.asarray(phase)*period,q))
    pred=batch(forecast,q,16)
    bands={k:np.percentile(y,[2.5,16,50,84,97.5],axis=0) for k,y in pred.items()}
    np.savez('bands.npz',**bands,grid=grid,phase=phase,t0=t0,P=period,indices=chosen)
if __name__=='__main__':display()

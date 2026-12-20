"""Conditional sensitivity of local dark draws to an opaque, luminous remnant."""
from pathlib import Path
import sys,json,os
from unittest.mock import patch
from zipfile import ZipFile
from scipy.special import logsumexp
from scipy.stats import truncnorm
from astropy.constants import G,M_sun,R_sun
H=Path(__file__).resolve().parent
R=H/'raw'
sys.path.insert(0,str(H.parent))
initial_dir=Path.cwd()
os.chdir(H.parent)
from joint import ns,da,load,model,likelihood,jax,jnp,jax_fit,parallel_ou,np,pd
os.chdir(initial_dir)

def extended(m,t,t1,r1):
    # Keep the original 19 tracks. The final cell uses a radius inferred from
    # the tabulated Montreal surface gravity. Never use that row's cooling age.
    a=np.loadtxt(R/'m_1.334.txt',skiprows=2,max_rows=61)
    assert min(t)>=a[0,0] and max(t)<=a[-1,0] and max(m)<=1.334
    gsun=(G*M_sun/R_sun**2).cgs.value
    r334=np.sqrt(gsun*1.334*10.**(-a[:,1]))
    f=np.maximum(0.,(m-1.30)/.034)
    b=np.asarray(jax.jit(jax.vmap(model.radius_solar))(np.minimum(m,1.30),t))
    r=np.exp((1-f)*np.log(b)+f*np.interp(np.log(t),np.log(a[:,0]),np.log(r334)))
    g=np.log10(gsun*m/r**2)
    assert min(g)>=6.5 and max(g)<=9.5
    def one(T1,T2,logg):
        return jnp.array([da.surface_flux(T2,logg,b,'DA')/da.core.surface_photon_flux(T1,b) for b in ['G','TESS']])
    light=np.asarray(jax.jit(jax.vmap(one))(t1,t,g))*(r/r1)[:,None]**2
    return r,light[:,0],light[:,1],g

def sequences():
    from zipfile import ZipFile
    rows=[]
    with ZipFile(R/'one_gr.data') as z:
        for name in sorted(z.namelist()):
            if not name.startswith('SEQUENCES/') or not name.endswith('_R.dat'):continue
            kind=name.split('/')[1]
            digits=name.split('/')[2][1:].split('_')[0].replace('CO','')
            mass=int(digits)/10**(len(digits)-1)
            a=np.loadtxt(z.open(name))[::-1]
            assert np.all(np.diff(a[:,0])>0) and a[0,0]<8000 and a[-1,0]>40000
            for temp in [8000,10000,12000,15000,20000,30000,40000]:
                age,g,r,mg,mrp=[np.interp(temp,a[:,0],a[:,k]) for k in [2,3,4,5,7]]
                rows.append(dict(core=kind,track_mass=mass,T=temp,age_Gyr=age,logg=g,R_sun=r,G3=mg,RP3=mrp,
                                 shadow_ppm_at_median_R1=(r/.97355)**2*1.e6))
    return pd.DataFrame(rows).sort_values(['core','T','track_mass'])
def tracks_at(core,T,grid,m,parallax):
    a=grid[(grid.core==core)&(grid['T']==T)]
    assert min(m)>=min(a.track_mass) and max(m)<=max(a.track_mass)
    def interp(k):return np.interp(m,a.track_mass,a[k])
    # Released GR tracks include G3 and RP3. Use the red flux ratio as a
    # proxy for TESS only in these conditional high-gravity stress tests.
    apparent=pd.read_csv('sed.csv').set_index('band').mag
    ap=pd.read_csv('raw/ap_xp.csv').iloc[0]
    def ratio(k,A):
        fraction=10**(-.4*(interp(k+'3')+5*np.log10(100/parallax)+A-apparent[k]))
        return fraction/(1-fraction)
    return interp('R_sun'),ratio('G',ap.ag_gspphot),ratio('RP',ap.arp_gspphot),interp('age_Gyr')

def weighted(v,w):
    j=np.argsort(v)
    return np.interp([.16,.5,.84,.95],np.cumsum(w[j])/np.sum(w[j]),v[j])
def inject(p,atmosphere='DA'):
    d=ns.derived(p)
    d.update(rwd_solar=p['rw'],f_g=p['fg'],beta_g=p['fg']/(1+p['fg']),f_tess=p['ft'])
    return d
def run(out,test=False):
    print(jax.devices(),flush=True)
    os.chdir(H.parent)
    data=load()
    with np.load('dark_samples.npz') as p:d=dict(p)
    with np.load('wd_samples.npz') as p:wd=dict(p)
    assert len(wd['m2'])==len(d['m2'])==76800
    rng=np.random.default_rng(52869345)
    grid=sequences()
    grid.to_csv(out/'gr.csv',index=False,float_format='%.10g')
    jax_fit.ou_whiten=parallel_ou
    L=da.Likelihood(data,oversample=15,order=40)
    def prediction(p):
        x=L.components(p)
        return jnp.array([x[k] for k in ['astrometry','phot','rv','phot_primary','phot_secondary']])
    fn=jax.jit(jax.vmap(prediction))
    def evaluate(sample,i,r,fg,ft):
        q={k:sample[k][i] for k in ns.KEYS}
        q.update(rw=r,fg=fg,ft=ft)
        batch=64
        pad=-len(i)%batch
        blocks={k:np.pad(v,(0,pad),mode='edge').reshape(-1,batch) for k,v in q.items()}
        with patch.object(da,'derived',inject):
            values=np.vstack([np.asarray(fn({k:v[j] for k,v in blocks.items()})) for j in range(len(blocks['rw']))])[:len(i)]
        assert np.isfinite(values).all()
        delta=values[:,:3]-np.column_stack([sample[k][i] for k in ['logAL','logPhot','logRV']])
        assert np.max(np.abs(delta[:,2]))<2e-6
        return delta
    i=np.linspace(0,len(d['m2'])-1,64,dtype=int)
    r,fg,ft,g=extended(*(wd[k][i] for k in ['m2','t2','t1','r1']))
    for a,k in zip([r,fg,ft],['rwd_solar','f_g','f_tess']):
        np.testing.assert_allclose(a,wd[k][i],rtol=2e-10)
    checks=dict(wd=np.max(abs(evaluate(wd,i,r,fg,ft)),axis=0),
                dark=np.max(abs(evaluate(d,i,np.full(len(i),1.e-7),np.zeros(len(i)),np.zeros(len(i)))),axis=0))
    print('replay',checks,flush=True)
    assert max(np.max(v) for v in checks.values())<2e-6
    result=dict(replay_max_abs_loglike_AL_TESS_RV=checks,seed=52869345,quantiles=[16,50,84,95],cases={})
    m=d['m2']
    ens=np.arange(len(m)).reshape(*d['shape'])
    group=np.broadcast_to(np.arange(64)//16,ens.shape).ravel()
    def example(tag,i,T,r,fg,ft,delta,tprior=False):
        logw=delta[:,0]+delta[:,1]
        if tprior:logw=logw+np.log(T)
        w=np.exp(logw-logsumexp(logw))
        yy=1.e6*ft/(1+ft)/(1+d['third_light'][i])
        g=group[i]
        rec=dict(draws=len(i),weight_ess=1/(w@w),max_weight=max(w),
                 m2=weighted(m[i],w),temperature=weighted(T,w),secondary_ppm=weighted(yy,w),
                 radius=weighted(r,w),mass_above_1p30=w[m[i]>1.3].sum(),
                 ensemble_median=[weighted(m[i][g==j],w[g==j])[1] for j in range(4) if (g==j).any()],
                 delta_loglike_05_50_95=np.percentile(delta[:,:2].sum(1),[5,50,95]))
        result['cases'][tag]=rec
        print(tag,len(i),np.round(rec['m2'],5),np.round(rec['temperature'],1),round(rec['weight_ess']),flush=True)
    i=np.where(m<1.334)[0]
    if test:i=i[::350]
    T=np.exp(rng.uniform(*np.log(likelihood.SPECS['t2'][2:]),size=len(i)))
    base=data['star']['teff']
    t1=truncnorm.rvs((4500-base)/200,(8500-base)/200,loc=base,scale=200,size=len(i),random_state=rng)
    r,fg,ft,grav=extended(m[i],T,t1,d['r1'][i])
    delta=evaluate(d,i,r,fg,ft)
    for key,sel in [('native',m[i]<1.299999),('radius_1p334',m[i]<1.334)]:
        for uniform in [False,True]:
            example(key+('_uniformT' if uniform else ''),i[sel],T[sel],r[sel],fg[sel],ft[sel],delta[sel],uniform)
    np.savez(out/'importance.npz',i=i,T=T,t1=t1,r=r,fg=fg,ft=ft,logg=grav,delta=delta)
    # Fixed temperatures have the same dark proposal and the same orbit priors.
    for kind,hi in [('CO',1.382),('ONe',1.369)]:
        i=np.where((m>=1.29)&(m<=hi))[0]
        if test:i=i[::250]
        for temp in [10000,20000]:
            r,fg,ft,_=tracks_at(kind,temp,grid,m[i],d['parallax'][i])
            delta=evaluate(d,i,r,fg,ft)
            example(kind+'_'+str(temp),i,np.full(len(i),temp),r,fg,ft,delta)
    (out/'boundary.json').write_text(json.dumps(result,indent=2,allow_nan=False,default=lambda a:a.tolist())+'\n')
if __name__=='__main__':run(Path(sys.argv[1]).resolve(),'--test' in sys.argv)

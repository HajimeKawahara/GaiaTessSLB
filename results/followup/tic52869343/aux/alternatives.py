"""Evaluate observational leverage without applying another likelihood."""
from uvflux import *
from astropy.constants import M_sun,G,R_sun
from scipy.optimize import brentq

def scenarios(out,u,da):
    dx=np.sqrt(u['primary']['fit_covariance'][2][2])
    av=u['primary']['Av']
    dm=5*np.log10(u['DA']['distance_pc'][2]/10)
    rows=[]
    for mass in [1.15,1.2,1.25,1.30,1.334]:
        name=R/('m_'+('1.334' if mass==1.334 else f'{mass:.2f}')+'.txt')
        n=int(name.read_text().split()[0])
        a=np.loadtxt(name,skiprows=2,max_rows=n)
        # At each mass the DA table supplies the gravity and absolute FUV.
        for av1 in [av-dx,av,av+dx]:
            def wd(t):
                g=np.interp(t,a[:,0],a[:,1])
                v=smag(np.exp(da([[av1,g,t],[0.,g,t]])[:,0]))
                return np.interp(t,a[:,0],a[:,40])+v[0]-v[1]+dm
            row=dict(mass=mass,Av=av1)
            for limit in [22,24,25]:
                row[f'wd_at_{limit}_K']=brentq(lambda t:wd(t)-limit,8000,30000)
                for key in ['ck04','solar']:
                    primary=u['primary'][key+'_AB'][0]
                    m=-2.5*np.log10(10**(-.4*limit)-10**(-.4*primary))
                    row[f'system_{key}_at_{limit}_K']=brentq(lambda t:wd(t)-m,8000,30000)
            rows.append(row)
    pd.DataFrame(rows).to_csv(out/'thresholds.csv',index=False,float_format='%.9g')

def leverage(u,da):
    samples=np.load(SOURCE/'wd_samples.npz')
    w=np.load(HERE/'mass/importance.npz')
    dark=np.load(SOURCE/'dark_samples.npz')
    extended=dark['parallax'][w['i']]
    key=u['primary']
    primary_ab=np.array(key['ck04_AB'])
    result={}
    for case,temp,r,g,plx,logw in [
        ('nominal',samples['t2'],samples['rwd_solar'],samples['logg_wd'],samples['parallax'],np.zeros(len(samples['t2']))),
        ('extended',w['T'],w['r'],w['logg'],extended,w['delta'][:,:2].sum(1))]:
        q=np.c_[np.full_like(temp,key['Av']),g,temp]
        wd=np.exp(da(q))*(r*RS/PC*plx/1000.)[:,None]**2
        for prior,factor in [('logT',np.ones_like(temp)),('T',temp)]:
            weight=factor*np.exp(logw-logw.max())
            weight/=weight.sum()
            light=3631*10**(-.4*primary_ab)
            ratio=wd/(light+wd)
            mag=smag(light+wd)
            def qtls(y):
                k=np.argsort(y)
                return np.interp([.05,.16,.5,.84,.95],np.cumsum(weight[k]),y[k])
            result[case+'_'+prior]=dict(ess=1/(weight@weight),
                system_FUV=qtls(mag[:,0]),only_wd_FUV=qtls(smag(wd[:,0])),
                delta_ug=qtls(mag[:,2]-mag[:,4]-primary_ab[2]+primary_ab[4]),
                FUV_brighter={str(limit):dict(system=weight@(mag[:,0]<limit),wd=weight@(smag(wd[:,0])<limit)) for limit in [22,23,24,25]},
                dominance_FUV_NUV=weight@(ratio[:,:2]>.5),
                fuv_above_90pct=weight@(ratio[:,0]>.9),nuv_above_10pct=weight@(ratio[:,1]>.1))
    return result

def dwarf(u):
    table=[]
    for line in (R/'dwarfs.txt').read_text().splitlines():
        v=line.split()
        if not v or v[0][0] not in 'FGKM' or not v[0].endswith('V') or len(v)!=32:continue
        try:table.append([float(v[i]) for i in [30,1,6,13,22,23]])
        except ValueError:continue
    a=np.unique(np.array(table),axis=0)
    assert a[:,0].min()<=.09 and a[:,0].max()>1.4
    def abs_mag(m):
        assert min(m)>=a[:,0].min() and max(m)<=a[:,0].max()
        g,ks,kw=[np.interp(m,a[:,0],a[:,j]) for j in [3,4,5]]
        return np.column_stack([g,ks,ks-kw])
    sed=pd.read_csv(SOURCE/'sed.csv').set_index('band')
    p=u['primary']
    obs=sed.loc[['G','Ks','W1'],'mag'].to_numpy()
    extinction_mag=np.array([.2334,*list(p['Av']*extinction(np.array([21590.,33526.])))])
    system=obs-5*np.log10(u['DA']['distance_pc'][2]/10)-extinction_mag
    def light(m):return 10**(-.4*(abs_mag(m)-system))
    examples={}
    for total in [1.15,1.20,1.254,1.314]:
        halves=np.linspace(.09,total/2,1001)
        ratio=light(halves)+light(total-halves)
        eq=ratio[-1]
        examples[str(total)]=dict(single_fraction=light([total])[0],equal_pair_fraction=eq,
            minimum_pair_fraction=ratio.min(0),smaller_mass_at_minimum=halves[ratio.argmin(0)],
            pair_over_primary_G=eq[0]/(1-eq[0]),pair_component_radius=np.interp(total/2,a[:,0],a[:,2]),
            pair_component_T=np.interp(total/2,a[:,0],a[:,1]))
    return dict(order=['G','Ks','W1'],system_abs_mag=system,main_sequence=examples)
def rp_test(out,u):
    grid=pd.read_csv(out/'mass_uv.csv')
    wd=np.load(SOURCE/'wd_samples.npz')
    prior=pd.read_csv(SOURCE/'raw/ap_xp.csv').iloc[0]
    apparent=pd.read_csv(SOURCE/'sed.csv').set_index('band').mag
    # Compare the RP approximation against the native TESS prediction by
    # evaluating exactly the same local draws with Montreal magnitudes.
    masses=np.array([1.15,1.20,1.25,1.30])
    ok=(wd['m2']>=1.15)&(wd['t2']>=8000)&(wd['t2']<30000)
    m=wd['m2'][ok]
    t=wd['t2'][ok]
    zp=5*np.log10(100/wd['parallax'][ok])
    def ratio(k,col,att):
        vals=[]
        for mass in masses:
            filename=R/f'm_{mass:.2f}.txt'
            x=np.loadtxt(filename,skiprows=2,max_rows=int(filename.read_text().split()[0]))
            vals.append(np.interp(t,x[:,0],x[:,col]))
        hi=np.clip(np.searchsorted(masses,m),1,len(masses)-1)
        i=np.arange(len(m))
        v=np.array(vals)
        abs_mag=v[hi-1,i]+(v[hi,i]-v[hi-1,i])*(m-masses[hi-1])/(masses[hi]-masses[hi-1])
        beta=10**(-.4*(abs_mag+zp+att-apparent[k]))
        return beta/(1-beta)
    return dict(draws=len(t),G_proxy_over_G=percentile(ratio('G',37,prior.ag_gspphot)/wd['f_g'][ok]),
                RP_proxy_over_TESS=percentile(ratio('RP',39,prior.arp_gspphot)/wd['f_tess'][ok]))
if __name__=='__main__':
    out=Path(sys.argv[1])
    uv=json.load(open(out/'uv.json'))
    da=model_grid('DA')
    scenarios(out,uv,da)
    write_json(out/'alternatives.json',dict(quantiles=[5,16,50,84,95],uv=leverage(uv,da),dwarf=dwarf(uv),proxy=rp_test(out,uv)))

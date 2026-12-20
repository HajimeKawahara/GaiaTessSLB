"""Check the sampling Jacobian, dense likelihood, integration and ephemeris."""
from sample import *
from slb5_epochs import analyze as shared
from types import SimpleNamespace
from scipy.special import logsumexp
from scripts.followup.slb6_phasecheck.core import rv_shape
from summary import posterior
from scipy.linalg import cho_factor,cho_solve

def verify(case,steps,burn):
    p,e=posterior(case,steps,burn)
    dark=case=='dark'
    D=np.load(f'{case}_weighted_{steps}.npz')
    z=D['chain'][burn//5:].reshape(-1,len(D['names']))
    L,names,unpack,fn=equip(case,15,40)
    grid=L.phot
    keys=list(p)
    q={k:v.ravel() for k,v in p.items()}
    use=np.argsort(e['logpost'].ravel())[-min(512,len(z)):]
    med=np.median(z,axis=0)
    i=use[np.argmin(np.sum(((z[use]-med)/np.std(z,axis=0))**2,axis=1))]
    chosen={k:float(v[i]) for k,v in q.items()}
    curve=ns.primary_curve if dark else da.light_curve
    al=ns.photocentre_al if dark else da.photocentre_al
    def calc(theta):
        return curve(grid['time'],theta,grid['exposure'],15,40)
    coarse=jax.jit(calc)
    fine=jax.jit(lambda a:curve(grid['time'],a,grid['exposure'],61,40))
    alg=jax.jit(lambda theta:al(L.ast_time,L.theta,theta))
    result=[]
    checks=[i,0,len(z)-1]
    for k in ['cosi','r1','period','m2']+([] if dark else ['t2']):
        ii=np.argsort(q[k]);checks.extend(ii[[len(ii)//40,-1-len(ii)//40]])
    mask=np.asarray(L.phot_mask)
    for ix in checks:
        theta={k:float(v[ix]) for k,v in q.items()}
        y=np.asarray(coarse(theta))
        dif=(y-np.asarray(fine(theta)))[mask]
        projection=alg({**theta,'cosi':-theta['cosi']})
        shared.model=SimpleNamespace(light_curve=lambda *a:None,photocentre_al=lambda *a:projection)
        L.atmosphere='DA' if not dark else 'dark'
        both=[]
        for sign in [1,-1]:
            par={**theta,'cosi':sign*theta['cosi']}
            projection=alg(par)
            ast=shared.ast_condition(L,par)
            both.append(ast['loglike'])
            if ix==i and sign==-1:pd.DataFrame(ast['rows']).to_csv(f'{case}_ast.csv',index=False)
        rv=L.data['rv']
        v=theta['gamma']+e['K'].ravel()[ix]*rv_shape(rv['time'],theta,epochs.TREF)
        var=rv['error']**2+np.exp(2*theta['log_rv_jitter'])
        chi=sum((rv['velocity']-v)**2/var)
        logrv=-.5*(chi+sum(np.log(2*np.pi*var)))
        rows=[];events=[]
        for j,event in enumerate(L.data['phot']):
            def cond(arr):
                shared.model.light_curve=lambda *a:arr
                return shared.phot_condition({**event,'provenance':'TESScut'},theta,'DA')
            n=len(event['time'])
            c=cond(y[j,:n]);flat=cond(np.ones(n))
            rows.append([event['sector'],event['kind'],event['cycle'],n,c['loglike'],flat['loglike'],c['loglike']-flat['loglike'],c['rms_ppm']])
            if ix==i:
                events.append(pd.DataFrame(dict(time=event['time'],sector=event['sector'],kind=event['kind'],raw=event['flux'],error=c['error'],baseline=c['baseline'],gp=c['gp'],model=c['model']-1)))
        likelihoods=np.array([logsumexp(both)-np.log(2),logrv,sum(r[4] for r in rows)])
        saved=np.array([e[k].ravel()[ix] for k in ['logAL','logRV','logPhot']])
        np.testing.assert_allclose(likelihoods,saved,rtol=0,atol=3e-5)
        result.append([ix,*abs(likelihoods-saved),abs(dif).max()*1e6,np.sum((dif/np.asarray(grid['error'])[mask])**2),sum(r[6] for r in rows),chi])
        if ix==i:
            pd.concat(events).to_csv(f'{case}_phot.csv',index=False)
            pd.DataFrame(rows,columns=['s','kind','j','n','logL','flat','delta','rms_ppm']).to_csv(case+'_delta.csv',index=False)
            Path(f'{case}_draw.json').write_text(json.dumps(dict(draw=int(i),p=theta,primary=float(e['tc_offset'].ravel()[i]+T+90*(P-theta['period'])),chi_rv=chi),indent=2))
    # Verify the coupled transformation determinant with central differences.
    def pair(z):
        pp,lj,_=unpack(z)
        return jnp.array([pp['lambda0'],pp['m2']]),lj
    pair=jax.jit(pair)
    dv=np.eye(len(names))[[1,names.index('m2')]]*1e-5
    J=np.stack([(pair(z[i]+v)[0]-pair(z[i]-v)[0])/2e-5 for v in dv])
    err=abs(np.linalg.slogdet(J)[1]-float(pair(z[i])[1]))
    assert err<2e-7
    frame=pd.DataFrame(result,columns=['draw','AL_error','RV_error','phot_error','max_ppm','weighted_square','delta_flat','chi_rv'])
    frame.to_csv(case+'_validation.csv',index=False)
    print('logdet error',err,'\n',frame.to_string(index=False))
if __name__=='__main__':verify(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))

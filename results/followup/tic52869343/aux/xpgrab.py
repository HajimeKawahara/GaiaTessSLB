from getcontrols import *
def candidates():
    p=pd.read_csv(R/'twins.csv')
    a=p[(p.ruwe<1.25)&(p.phot_variable_flag=='NON_VARIABLE')&(p.blended==0)&(p.source_id!=int(sid))&
        p.phot_g_mean_mag.between(12.1,14.4)&(p.parallax>20*p.parallax_error)].copy()
    a['dist']=np.sqrt(((a.teff-5821.3755)/100)**2+((a.logg-4.4363)/.14)**2+((a.mh+.045)/.13)**2+
                      ((a.bp_rp-.898)/.03)**2+((a.ag-.2334)/.08)**2)
    return a.nsmallest(100,'dist')
if __name__=='__main__':
    t=candidates()
    print(t.dist.describe(),flush=True)
    ids=t.source_id.to_numpy()
    tasks={f'xpstars_{i}.vot':dl('XP_SAMPLED',rel='Gaia DR3').replace(sid,','.join(map(str,ids[i:i+20]))) for i in range(0,len(ids),20)}
    from marchives import query
    tasks.update({'mastgalex_check.json':query('Mast.Caom.Filtered.Position',columns='*',filters=[dict(paramName='obs_collection',values=['GALEX'])],position='102.073642, -33.017858, 0.05'),
        'spxlist.xml':tap('https://irsa.ipac.caltech.edu/TAP/sync',"SELECT TOP 1200 obs_id,instrument_name,access_url,em_min,em_max,t_min,t_max,dataproduct_type FROM spherex.obscore WHERE 1=CONTAINS(POINT('ICRS',102.073642,-33.017858),s_region)",'votable')})
    run(tasks,2)

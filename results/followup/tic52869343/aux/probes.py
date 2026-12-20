"""Compare conditional WD contrast through real near- and far-UV filter profiles."""
from uvflux import *
def run(out):
    names=['F148W','F169M','UVM2','UVW2','UVW1']
    extra=bands()[:2]+[parse_single_table(R/f'filter_{n}.xml').to_table() for n in names]
    pivot,ck,sun,red,red_sun=primary(extra)
    base=json.loads((out/'uv.json').read_text())
    q=base['DA']
    grid=pd.read_csv(out/'uv_grid.csv')
    t=grid.temperature_K.to_numpy()
    f=np.exp(model_grid('DA',extra)(np.column_stack([np.full_like(t,base['primary']['Av'],dtype=float),
                    np.full_like(t,q['reference_logg'],dtype=float),t])))*q['reference_scale']
    np.testing.assert_allclose(smag(f[:,0]+ck[0]),grid.FUV_system_ab,atol=2e-6,rtol=0)
    np.testing.assert_allclose(smag(f[:,1]+ck[1]),grid.NUV_system_ab,atol=2e-6,rtol=0)
    rows=[]
    for i,name in enumerate(['FUV','NUV',*names]):
        for j,temp in enumerate(t):
            wd=f[j,i]
            rows.append(dict(band=name,pivot_A=pivot[i],temperature_K=temp,wd_AB=smag(wd),
                        primary_ck_AB=smag(ck[i]),primary_sun_AB=smag(sun[i]),system_AB=smag(wd+ck[i]),
                        depth_ck=wd/(wd+ck[i]),depth_sun=wd/(wd+sun[i]),primary_red_ck=red[i],primary_red_sun=red_sun[i]))
    pd.DataFrame(rows).to_csv(out/'uv_filters.csv',index=False,float_format='%.9g')
if __name__=='__main__':run(Path(sys.argv[1]))

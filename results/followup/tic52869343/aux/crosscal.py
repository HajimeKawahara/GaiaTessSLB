"""Independent UV scale check, mass dependence and Gaia DR4 beaming amplitudes."""
from zipfile import ZipFile
from uvflux import *
from astropy.constants import G,M_sun

def wdchecks(o):
    da=model_grid('DA')
    distance=o['DA']['distance_pc'][2]
    Av=o['primary']['Av']
    base=np.array(o['primary']['ck04_AB'])
    ary=[]
    for mass in [1.15,1.2,1.25,1.3,1.334]:
        name=R/('m_'+('1.334' if mass==1.334 else f'{mass:.2f}')+'.txt')
        n=int(name.read_text().split()[0])
        grid=np.loadtxt(name,skiprows=2,max_rows=n)
        assert grid.shape==(n,49)
        for row in grid:
            T,g=row[:2]
            if T not in [6000,7000,8000,10000,12000,15000,18000,20000,25000,30000,40000]:continue
            scale=G.cgs.value*M_sun.cgs.value*mass/10**g/(10*PC)**2
            pair=np.array([[0,g,T],[Av,g,T]])
            if g>9.5:continue
            raw,red=smag(np.exp(da(pair))*scale)
            corr=red-raw
            abs_mags=row[40:48]
            app=abs_mags+corr+5*np.log10(distance/10)
            f=10**(-.4*(app-base))
            delta=-2.5*np.log10(1+f)
            ary.append(dict(mass=mass,T=T,logg=g,radius_Rsun=np.sqrt(scale)*10*PC/RS,
                age_Gyr=row[-1]/1e9,Montreal_FUV=app[0],Montreal_NUV=app[1],FUV_total=base[0]+delta[0],
                NUV_total=base[1]+delta[1],delta_ug=delta[2]-delta[4],delta_vg=delta[3]-delta[4],
                Warwick_minus_Montreal_FUV=raw[0]-abs_mags[0],Warwick_minus_Montreal_NUV=raw[1]-abs_mags[1]))
    return pd.DataFrame(ary)
def response(cw,cf,av,k):
    z=ZipFile(R/'gaia-dr4-passbands-20261218.zip')
    table=np.loadtxt(z.open(next(n for n in z.namelist() if n.endswith('ExtPhotSystemDR4_v3.5.txt') and '__MACOSX' not in n)))
    fil=table[:,[1,3,5]]
    fil[fil>1.5]=0.
    tw=table[:,0]*10
    tess=parse_single_table(HERE.parents[3]/'data/raw/wd_model/tess_response.xml').to_table()
    vel=k/299792.458
    ds=np.sqrt((1+vel)/(1-vel))
    def beam(fw,ft):
        def integral(D):
            # Integrate piecewise using all shifted model and passband knots.
            w=np.union1d(fw,cw[(cw>D*fw[0])&(cw<D*fw[-1])]/D)
            response=np.interp(w,fw,ft)*w*10**(-.4*av*dust(w))
            return np.trapezoid(response*D**5*np.interp(w*D,cw,cf),w)
        return 5.e5*(integral(ds)-integral(1/ds))/integral(1.)
    return np.array([beam(tw,y) for y in fil.T]+[beam(np.asarray(tess['Wavelength'],float),np.asarray(tess['Transmission'],float))])
def run(out):
    o=json.loads((out/'uv.json').read_text())
    results=wdchecks(o)
    results.to_csv(out/'mass_uv.csv',index=False,float_format='%.10g')
    ck=pd.read_csv(SOURCE/'wd_summary.csv').set_index('parameter')
    k=ck.loc['K_kms','median']
    w0=fits.getdata(SOURCE/'raw/ckp00_5750.fits',1)['WAVELENGTH'].astype(float)
    flux=[]
    for m in ['ckm05','ckp00']:
        rows=[]
        for t in [5500,5750,6000,6250]:
            spec=fits.getdata((SOURCE/'raw' if t<6000 else RAW)/f'{m}_{t}.fits',1)
            rows.append([spec[g] for g in ['g40','g45']])
        flux.append(rows)
    interp=RegularGridInterpolator(([-.5,0],[5500,5750,6000,6250],[4.,4.5]),np.array(flux,float))
    cases=[]
    for c in o['primary']['ck04_sensitivity']:
        f=interp([[c['mh'],c['temperature_K'],c['logg']]])[0]
        cases.append({**{k:v for k,v in c.items() if k!='AB'},'predicted_ppm':response(w0,f,c['Av'],k)})
    sol=fits.getdata(R/'solar.fits',1)
    solar=response(np.asarray(sol['WAVELENGTH'],float),np.asarray(sol['FLUX'],float),o['primary']['Av'],k)
    write_json(out/'beaming.json',dict(K_kms=k,order=['G','BP','RP','TESS'],CK04=cases,solar_ppm=solar))
if __name__=='__main__':run(Path(sys.argv[1]))

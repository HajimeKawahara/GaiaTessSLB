"""Interpret the archived GAMS rows, summarize paired tests and show which observations overlap."""
from read_release import *
from scipy.optimize import brentq
import numpy as np
import sys
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt

def gams():
    ids='5583084926455785728'
    gate=json.loads(read('inputs/gate_v0_v5_live_receipt.json'))
    records=gate['gams_tap']
    target={}
    for name,entry in records.items():
        stars=[v for v in entry['rows'] if v['source_id']==ids]
        assert len(stars)==1 and entry['http_status']==200
        target[name.split('.')[-1]]=stars[0]
    orbit=target['orbits']
    hit=target['derived_nss']
    nss=pd.read_csv('raw/nss_two_body_orbit.csv').iloc[0]
    star=pd.read_csv('raw/gaia_source.csv').iloc[0]
    masses=pd.read_csv('aux/raw/nss_masses.csv').iloc[0]
    assert all(int(v.source_id)==int(ids) for v in [star,nss,masses])
    for k in ['period','semi_major_axis','eccentricity']:
        np.testing.assert_allclose(orbit[k],nss[k],rtol=2e-8)
    def simple(plx,m1):
        gamma=float(nss.semi_major_axis/plx*(365.25/nss.period)**(2/3))
        amrf=gamma/m1**(1/3)
        q=brentq(lambda x:x/(1+x)**(2/3)-amrf,.01,5.)
        return dict(m1=m1,parallax=plx,gamma=gamma,amrf=amrf,q_min=q,m2_min=q*m1)
    px=nss.parallax-star.tentative_parallax_bias
    nominal=simple(px,masses.m1)
    np.testing.assert_allclose([nominal['gamma'],nominal['amrf'],nominal['q_min']],
        [orbit['gamma'],hit['amrf'],hit['q_min']],rtol=1.e-6)
    assert orbit['q_nss41_orbit_cuts']=='True' and hit['status']=='ok'
    info=dict(origin='Third-party frozen GAMS TAP rows from inputs/gate_v0_v5_live_receipt.json. Direct service connection failed.',
              tap_urls={k:v['url'] for k,v in records.items()},utc=records['gams_dr4.derived_nss']['utc'],
              source_sha256={k:v['resp_sha256'] for k,v in records.items()},derived_nss=hit,
              table41_cuts=orbit['q_nss41_orbit_cuts'],dr3_cuts=orbit['q_dr3_all'],nss_flags=orbit['flags'],
              measured_a_mas=nss.semi_major_axis,m1_source=masses.m1_ref,corrected=nominal,uncorrected=simple(nss.parallax,masses.m1),
              mass_range=[simple(px,x) for x in [masses.m1_lower,masses.m1_upper]],
              interpretation='P_tr tests the luminous pair envelope. It is neither eclipse probability nor odds for a WD or NS.')
    return info
def present(out):
    load=lambda n:json.loads((out/(n+'.json')).read_text())
    ref=load('release')
    native=pd.read_csv(out/'comparison.csv')
    fits=pd.read_csv(out/'shape.csv')
    hold=pd.read_csv(out/'shape_folds.csv')
    forecast=pd.read_csv(out/'forecast_comparison.csv')
    xtra=json.loads(read('results/p2_verification_results.json'))['candidate_B_tic52869343']
    veto=xtra['asteroid_veto_raw_receipts']
    ref['external']['archived_asteroid_summary']=dict(n=veto['n_windows_checked'],skybot_hits=veto['skybot_total_hits_all12'],
        closest_px=min(x['min_sep_px'] for x in veto['horizons_at_tess_objects']))
    check=load('shape_check')
    summary=dict(target='TIC 52869343',source_id='5583084926455785728',release=ref,gams=gams(),fits=fits.to_dict('records'),
        model=load('shape'),shape_simulations=check,
        paired_visits=int(sum(x['frames'] for x in ref['overlap'])),
        limits='Overlapping TESS images and Gaia observations. The 2026 data entered selection. Local shape tests condition on clocks and noise.')
    (out/'comparison.json').write_text(json.dumps(summary,indent=2,allow_nan=False,default=lambda x:x.item())+'\n')
    cols=['sector','j','cycle_k','t_center_btjd','joint_q025','joint_q50','joint_q975','ref_q025','ref_q50','ref_q975',
          'posterior_delta_min','published_minus_joint_min','grid_in_joint_95','intervals_overlap','quad_mean_ppm','quad_err_ppm',
          'published_gaia','published_gaia_err','published_fit','published_fit_err','original','original_err']
    native[cols].to_csv(out/'paired.csv',index=False,float_format='%.12g')
    ink='#122C43'; cyan='#017C79'; blue='#3068AA'; orange='#C45227'; gray='#566B7A'
    mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':9.6,'pdf.fonttype':42,'axes.spines.top':False,
        'axes.spines.right':False,'axes.edgecolor':'#AAC0CB','axes.labelcolor':ink,'text.color':ink,
        'xtick.color':gray,'ytick.color':gray,'xtick.labelsize':8.8,'ytick.labelsize':8.8,'axes.titlepad':10,
        'legend.frameon':False,'legend.fontsize':8.3,'axes.axisbelow':True,'grid.color':'#E2ECF0','grid.linewidth':.7})
    f,ax=plt.subplots(2,2,figsize=(13.3,8.8))
    f.subplots_adjust(left=.08,bottom=.116,right=.966,top=.796,wspace=.25,hspace=.60)
    a,b,c,d=ax.flat
    f.text(.05,.951,'TIC 52869343     /     EXTERNAL COMPARISON',size=10,color=cyan,weight='bold')
    f.text(.96,.951,'SKYDEX v1.0.0     /     19 DEC 2026',size=9.3,color=gray,ha='right')
    f.text(.05,.892,'Two extractions share the same TESS images',size=21,weight='bold')
    f.text(.05,.852,'All 53,375 timestamps and overlapping 11 × 11 pixels match. A separate reduction tests reproducibility. It adds no new exposures.',size=11,color=gray)
    for panel,title in zip(ax.flat,['A    Amplitudes at the published refined times','B    Timing relative to the local DA median',
        'C    Two fitted shapes at the local DA clock','D    Shape preference depends on the clock']):
        panel.set_title(title,loc='left',size=11.6,weight='bold')
        panel.grid(axis='y')
    i=np.arange(12)
    for panel in [a,b]:
        panel.axhline(0,color=ink,lw=.85)
        panel.set_xticks(i,[str(k) for k in native.cycle_k],rotation=40)
        panel.set_xlabel('Cycle relative to Sector 87')
        panel.set_xlim(-.65,11.65)
    a.errorbar(i-.105,native.quad_mean_ppm,yerr=native.quad_err_ppm,fmt='o',capsize=2,color=orange,ms=4.6,label='SkyDex PRF')
    a.errorbar(i+.105,native.published_fit,yerr=native.published_fit_err,fmt='o',capsize=2,color=cyan,ms=4.6,label='Local profile')
    a.set(ylim=(-1130,4000),ylabel='Template amplitude  (ppm)')
    a.legend(loc='upper left',ncol=2)
    a.text(1.07,-905,'No long baseline in S7',fontsize=8.3,color=gray)
    for k,off,col,lab in [('joint',-.115,cyan,'Local 95%'),('ref',.115,blue,'SkyDex 95%')]:
        y=native[k+'_q50']
        b.errorbar(i+off,(y-native.joint_q50)*1440,
                  yerr=[(y-native[k+'_q025'])*1440,(native[k+'_q975']-y)*1440],
                  fmt='o',ms=4,color=col,capsize=2,label=lab)
    b.scatter(i,native.published_minus_joint_min,c=orange,s=21,marker='D',label='SkyDex grid',zorder=4)
    b.set(ylim=(-105,136),ylabel='Center offset  (minutes)')
    b.legend(loc='upper right',ncol=3,columnspacing=.85,handletextpad=.4)
    best=fits.query("clock=='joint' and noise=='representative'").iloc[0]
    x=np.linspace(-5,5,4001)
    h=2*x*np.sqrt(35/36)/best.limb_fwhm_h
    c.plot(x,best.limb_peak_ppm*np.where(abs(h)<1,.4+.6*np.sqrt(np.maximum(0.,1-h*h)),0),color=cyan,lw=2.3,label='Limb template')
    c.plot(x,best.gaussian_peak_ppm*np.exp(-4*np.log(2)*(x/best.gaussian_fwhm_h)**2),color=orange,lw=2,ls='--',label='Gaussian')
    c.set(xlabel='Hours from center',ylabel='Intrinsic fitted pulse  (ppm)',xlim=(-5,5),ylim=(-100,1920))
    c.legend(loc='upper left',ncol=2)
    q=fits[fits.noise=='representative'].set_index('clock').loc[['gaia','pre2026','published','search','joint']]
    j=np.arange(len(q))
    d.bar(j-.17,q.limb_minus_gaussian,.32,color=cyan,label='All windows')
    d.bar(j+.17,q.held_difference,.32,color=blue,label='Hold out one sector')
    d.axhline(0,color=ink,lw=.8)
    d.set_xticks(j,['Gaia\nnominal','SkyDex\nearly','SkyDex\nrefined','Local\nsearch','Local\njoint'])
    d.set(ylabel='Log likelihood, limb − Gaussian',ylim=(-4,6))
    d.legend(loc='upper left',ncol=2)
    f.text(.05,.032,'A uses formal errors. B compares correlated predictions. C shows intrinsic profiles before exposure averaging. D refits only height and width at each fixed clock.',fontsize=9.2,color=gray)
    f.savefig(out/'comparison.pdf',metadata={'CreationDate':None,'ModDate':None,'Title':'TIC 52869343 | External comparison'})
if __name__=='__main__':present(Path(sys.argv[1]))

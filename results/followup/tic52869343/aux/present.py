"""Collect the audited measurements and plot conditional diagnostics."""
from pathlib import Path
import json,sys
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import FuncFormatter
O=Path(sys.argv[1])
B=Path('..')
def load(key,path=O):return json.loads((path/(key+'.json')).read_text())
def frame(key,path=O,**kwargs):return pd.read_csv(path/(key+'.csv'),**kwargs)
def clean(t):return json.loads(t.to_json(orient='records',double_precision=10))
def fit(tag):
    t=frame(tag+'_summary',B)
    ids=['period','epoch_btjd','K_kms','gamma','e','impact','m1','r1','m2','parallax','rwd_solar','t2','cooling_Gyr',
         'duration_hours','peak_ppm','secondary_depth_ppm']
    return t[t.parameter.isin(ids)].set_index('parameter')[['q16','median','q84','q95']].to_dict('index')
fuv=frame('uv_filters')
u=load('uv')
s=load('survey')
timing=load('timing')
alts=load('alternatives')
mass=load('boundary',Path('mass'))
mod=load('modulation')['measurements']
g=frame('gaia_phot')
field=frame('field')
ctrl=load('control')
rv=frame('rvs')
rvs=load('rvs')
spx=frame('spx')
clean_spx=spx.query("status=='clean'")
bands=frame('spx_bands')
xp,xp4=frame('xp'),frame('xp4')
phase=frame('phase',B)
blend=frame('blends',dtype={'tic':str,'gaia':str})
node=frame('neighbors',dtype={'tic':str,'source_id':str})
more=frame('extra_stacks').query('tic == 52869343')
q=frame('queries')
assert len(q[q.region=='off-target control'])==2
assert len(clean_spx)==bands.query('release=="all"').n.sum()
assert not any(v['in_moc'] for v in s['GALEX'].values())
assert abs(mass['cases']['native']['m2'][1]-fit('wd')['m2']['median'])<.002
assert np.allclose(g[g.in_primary>.5].btjd,[x['btjd'] for x in ctrl['centers']])
assert (field.iloc[1:].block_z>=field.iloc[0].block_z).sum()==0
assert xp4.n.eq(100).all()
summary=dict(tic='52869343',gaia_dr4='5583084926455785728',date_utc='2026-12-19',
    status='incomplete',decision='Retain for targeted follow-up. Do not promote to the manuscript.',
    reason='The optical pulse lacks independent confirmation. The compact companion type, source attribution and the high-mass boundary remain open.',
    next_review='Review independent resolved pulse photometry, far-UV flux or occultation data, or a high-mass refit with a tested physical prior.',
    scope='Exploratory diagnostics on a previously selected source. All UV fluxes are predictions. The earlier orbit samples are inputs.',
    catalog=load('catalogs'),archive=dict(rows=len(q),unique_requests=int(q.file.nunique()),results=s),
    joint_input=dict(wd=fit('wd'),dark=fit('dark'),stack=load('stack',B),phase=clean(phase.iloc[:2]),SED=clean(frame('sed',B))),
    prediction=dict(primary=u['primary'],field=u['field'],DA={k:v for k,v in u['DA'].items() if k not in ['conditional_examples']},
                    tests=alts,timing=timing),
    mass_test=mass,gaia_photometry=load('gaia_phot'),beaming=load('beaming'),
    modulation={b:{k:v for k,v in d.items() if k in ('base','scan','pair','first','last','week')} for b,d in mod.items()},
    field_control=ctrl,gaia_rvs=rvs,comparison=clean(pd.concat([xp.iloc[:4].assign(basis='DR3',use_bp_rp=True),xp4.query('lo_nm<404')])),
    infrared=dict(status=spx.status.value_counts().to_dict(),release=spx.release.value_counts().to_dict(),
                    median_ratio=float((clean_spx.mJy/clean_spx.predicted_mJy).median()),detectors=clean(bands)),
    neighbor_fits=clean(blend.iloc[:3]),nearest_transits=clean(node.iloc[:6]),other_tess=clean(more.query('span==0.4')))
(O/'multiwavelength.json').write_text(json.dumps(summary,indent=2,allow_nan=False,ensure_ascii=False)+'\n')
ink='#122C43'; cyan='#017C79'; blue='#3068AA'; orange='#C45227'; pale='#E2ECF0'; gray='#566B7A'; light='#86ACB7'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'axes.spines.top':False,
    'axes.spines.right':False,'axes.edgecolor':'#AAC0CB','axes.labelcolor':ink,'text.color':ink,
    'xtick.color':gray,'ytick.color':gray,'xtick.labelsize':9,'ytick.labelsize':9,
    'legend.frameon':False,'legend.fontsize':8.6,'lines.linewidth':1.9,'axes.titlepad':10,
    'axes.labelpad':5,'axes.axisbelow':True,'grid.color':pale,'grid.linewidth':.7})
def page(num,title,subtitle):
    fig,ax=plt.subplots(2,2,figsize=(13.3,8.8))
    fig.subplots_adjust(left=.079,bottom=.115,right=.965,top=.793,wspace=.252,hspace=.56)
    fig.text(.049,.949,'TIC 52869343     /     GAIA DR4   5583084926455785728',fontsize=10,color=cyan,weight='bold')
    fig.text(.963,.949,f'FOLLOW-UP     /     19 DEC 2026     /     {num:02}    ',ha='right',fontsize=9,color=gray)
    fig.text(.048,.892,title,fontsize=21,weight='bold')
    fig.text(.05,.854,subtitle,fontsize=11,color=gray)
    for a in ax.flat:a.grid(axis='y')
    return fig,ax.flatten()
def title(a,t):a.set_title(t,loc='left',size=11.7,color=ink,weight='bold')
def note(a,t,x=.035,y=.94,**kw):
    a.text(x,y,t,va='top',transform=a.transAxes,fontsize=9,color=gray,**kw)
def footer(f,t):
    f.text(.05,.033,t,fontsize=9.25,color=gray)
    pdf.savefig(f)
    plt.close(f)
def band(a,t):
    a.set_xlabel('DA temperature  (1,000 K)')
    a.set_xlim(5.5,25.5)
    a.set_xticks([6.676,10,12,15,20,25],['6.68','10','12','15','20','25'])
    a.axvline(6.676,color=light,lw=1,ls=':')
    title(a,t)
def uvpage():
    f,(a,b,c,d)=page(1,'Far-UV light would reveal a hot companion',
        'GALEX missed this field. The ultraviolet curves are predictions for a hydrogen atmosphere at fixed radius and gravity.')
    band(a,'A    Predicted GALEX FUV magnitude')
    z=fuv.query("band=='FUV' and temperature_K<=25000")
    t=z.temperature_K/1e3
    a.plot(t,z.system_AB,'o-',ms=4,color=cyan,label='System, CK04 primary')
    a.plot(t,-2.5*np.log10(10**(-.4*z.primary_sun_AB)+10**(-.4*z.wd_AB)),color=blue,ls='--',label='System, solar primary')
    a.plot(t,z.wd_AB,ls=':',color=orange,label='WD alone')
    a.axhline(24,color=gray,ls='--',lw=.9)
    a.text(23.9,25.4,'24 AB example',ha='right',fontsize=8.8,color=gray)
    a.set(ylim=(35,18),ylabel='AB magnitude   (brighter above)')
    a.legend(loc='lower right',ncol=1)
    band(b,'B    Light lost during full occultation')
    for key,col,lab in [('F148W',cyan,'UVIT F148W'),('UVM2',blue,'UVOT UVM2'),('NUV',orange,'GALEX NUV'),('UVW1',ink,'UVOT UVW1')]:
        z=fuv.query('band==@key and temperature_K<=25000')
        b.fill_between(t,z.depth_sun*100,z.depth_ck*100,color=col,alpha=.15,linewidth=0)
        b.plot(t,z.depth_ck*100,color=col,label=lab,lw=1.8)
    b.set(yscale='log',ylim=(.0008,480),ylabel='Fraction of system light  (%)')
    b.set_yticks([.001,.01,.1,1,10,100],['0.001','0.01','0.1','1','10','100'])
    b.legend(loc='lower right',ncol=2,columnspacing=1.4)
    note(b,'Shading spans two primary spectra',.04,.97)
    title(c,'C    Blue residuals relative to matched stars')
    fieldsm=u['field']['linear_controls']['gaia']
    xp4s=xp4.query("basis=='basic' and use_bp_rp==True")
    shifts=np.r_[[k['residual'] for k in fieldsm],xp.residual_mag.iloc[:2],xp4s.residual_mag.iloc[:2]]
    sig=np.r_[[k['control_MAD_sigma'] for k in fieldsm],xp.robust_scatter_mag.iloc[:2],xp4s.robust_scatter_mag.iloc[:2]]
    c.axhline(0,color=ink,lw=.9)
    for i,col in enumerate([orange,blue,cyan]):
        sel=np.arange(i*2,i*2+2)
        c.errorbar(sel,1000*shifts[sel],yerr=1000*sig[sel],fmt='o',ms=6,color=col,capsize=3)
    c.set_xticks(range(6),['SkyMapper\n$u-g$','SkyMapper\n$v-g$','DR3 XP\n336–360','DR3 XP\n340–370','DR4 XP\n336–360','DR4 XP\n340–370'],fontsize=8.7)
    c.set(xlim=(-.55,5.55),ylim=(-36,39),ylabel='Target − prediction  (mmag)')
    note(c,'Bars show robust field scatter. XP bands are in nm.',.025,.962)
    title(d,'D    Infrared spectrum relative to the fitted star')
    for key,col in [('dr1',blue),('qr3',cyan)]:
        r=clean_spx.query('release==@key')
        d.scatter(r.wavelength_um,r.mJy/r.predicted_mJy,s=10,c=col,alpha=.56,lw=0,label='SPHEREx '+key.upper())
    for row in bands.query('release=="all"').itertuples():
        d.hlines(row.ratio,row.lo,row.hi,colors=ink,lw=2.1)
    nh=frame('sed',B).iloc[5:10]
    d.scatter([1.235,1.662,2.159,3.35,4.60],nh.ratio,s=33,marker='D',c=orange,label='2MASS / WISE',zorder=5)
    d.axhline(1,lw=.9,ls='--',color=gray)
    d.set(xlim=(.6,5.15),ylim=(.885,1.21),xlabel='Wavelength  (µm)',ylabel='Flux / CK04 prediction')
    d.legend(loc='upper left',ncol=3,handlelength=1,columnspacing=.7)
    note(d,'Dark lines show detector medians.',.295,.10)
    footer(f,'Forecast at 422 pc with extinction $A_V$ = 0.251 mag. Stellar calibration, activity, WD radius and atmosphere affect the UV contrast. The 24 AB line is illustrative.')
def gaia_page():
    f,(a,b,c,d)=page(2,'Gaia photometry follows the orbital velocity',
        'The phase and sign come from the orbit. The broad modulation is consistent with beaming. Three G visits near conjunction give weak constraints.')
    title(a,'A    G flux outside both conjunctions')
    t=g[g.g_use&(abs(g.primary_time_days)>.45)&(abs(g.secondary_time_days)>.45)]
    r=mod['g']['base']
    assert len(t)==r['n']
    ang=t.angle.to_numpy()
    q=ang/(2*np.pi)%1
    beta=r['coef']
    y=t.g.to_numpy()-(beta[1]+beta[2]*np.cos(ang)-beta[3]*np.cos(2*ang)+beta[4]*np.sin(2*ang))
    unc=t.g_sd.to_numpy()
    a.scatter(q,y,s=14,c=light,alpha=.9,linewidths=0,label='72 visits')
    for i in range(10):
        mask=(q>=i/10)&(q<(i+1)/10)
        if not np.any(mask):continue
        w=1/unc[mask]**2
        a.errorbar(np.average(q[mask],weights=w),np.average(y[mask],weights=w),
                   1/np.sqrt(w.sum()),fmt='o',ms=5.2,color=ink,capsize=2.5,zorder=5)
    xx=np.linspace(0,1,300)
    a.plot(xx,beta[0]*np.sin(2*np.pi*xx),color=cyan,label='G fit')
    a.plot(xx,load('beaming')['CK04'][0]['predicted_ppm'][0]*np.sin(2*np.pi*xx),color=orange,ls='--',lw=1.5,label='CK04 beaming')
    a.set(xlim=(0,1),ylim=(min(-4200,y.min()-300),max(5200,y.max()+1300)),xlabel='Orbital phase from foreground conjunction',ylabel='G residual  (ppm)')
    a.legend(loc='upper right',ncol=3,columnspacing=1.)
    note(a,'Bin bars show formal errors.',.03,.11)
    title(b,'B    Same phase test on 225 nearby stars')
    b.hist(field.block_z.iloc[1:],bins=np.arange(-4.25,4.251,.5),color=light,edgecolor='white',lw=.9)
    b.axvline(field.block_z[0],color=orange,lw=2.4)
    b.set(xlim=(-4.3,4.45),xlabel='G sine amplitude / block uncertainty',ylabel='Comparison stars')
    note(b,'TIC 52869343\n+881 ± 236 ppm\nStricter AF selection',.605,.91)
    title(c,'C    Spectral lines sharpen in the primary frame')
    w=rv.wavelength_nm
    for col,color,ls,lab in [('mean',orange,'-','DR4 mean'),('constant',gray,':','One velocity'),('aligned',cyan,'-','Orbital RV'),('solar',blue,'--','Solar controls')]:
        c.plot(w,rv[col],ls=ls,lw=1.9 if ls=='-' else 1.55,color=color,label=lab)
    c.set(xlim=(853.79,855.08),ylim=(.38,1.24),xlabel='Wavelength near the Ca II line  (nm)',ylabel='Normalized RVS flux')
    c.legend(loc='upper center',ncol=2,columnspacing=1.5)
    note(c,'52 epochs',.035,.15)
    title(d,'D    G visits near predicted lensing pulses')
    hit=g[g.in_primary>.5].reset_index(drop=True)
    diff=ctrl['centers']
    idx=np.arange(len(hit))
    d.axhline(0,color=gray,lw=.9)
    d.errorbar(idx-.11,hit.g,hit.g_sd,fmt='o',capsize=3,ms=6,color=blue,label='Catalog mean removed')
    d.errorbar(idx+.11,[row['g'] for row in diff],hit.g_sd,fmt='o',capsize=3,ms=6,color=cyan,label='Field median removed')
    d.scatter(idx,hit.box_ppm,marker='_',c=orange,s=215,linewidths=2.4,label='DA box prediction',zorder=4)
    d.set_xticks(idx,[f'{t:.3f}\n{p:.0%} in pulse' for t,p in zip(hit.btjd,hit.in_primary)])
    d.set(xlim=(-.48,2.48),ylim=(-2650,4090),ylabel='G deviation  (ppm)')
    d.legend(loc='upper center',ncol=2,fontsize=8.1,columnspacing=.95)
    footer(f,'A removes the fitted constant and other harmonics. B uses day blocks. D shows BTJD and renormalized errors without field uncertainty. RVS spectra share data with the orbit.')
def constraints():
    f,(a,b,c,d)=page(3,'The high-mass boundary changes the inference',
       'The fit permits a very faint, massive white dwarf. Orbit and optical pulses alone leave the nature of the secondary open.')
    title(a,'A    Companion mass within each fitted model')
    w=np.load(B/'wd_samples.npz')
    dark=np.load(B/'dark_samples.npz')
    v=np.load('mass/importance.npz')
    weights=v['delta'][:,:2].sum(1)
    bins=np.r_[np.arange(.85,1.30001,.01),1.310,1.32,1.33,1.334,np.arange(1.34,1.84,.01)]
    for massval,weight,color,lab in [(dark['m2'],None,ink,'Dark point lens'),(dark['m2'][v['i']],np.exp(weights-weights.max()),orange,'DA to 1.334'),
                                (w['m2'],None,cyan,'DA to 1.30')]:
        a.hist(massval,bins=bins,weights=weight,density=True,histtype='step',color=color,lw=1.8,label=lab)
    a.legend(loc='upper left')
    a.set(xlim=(1,1.58),xlabel='Companion mass  ($M_\\odot$)',ylabel='Conditional density  ($M_\\odot^{-1}$)')
    note(a,'31.5% above 1.30\nin the extended test',.64,.88)
    title(b,'B    How much of the model is brighter in FUV?')
    for key,col,ls,lab in [('nominal_logT',cyan,'-','1.30, log T'),('nominal_T',cyan,'--','1.30, uniform T'),
                         ('extended_logT',orange,'-','1.334, log T'),('extended_T',orange,'--','1.334, uniform T')]:
        proj=alts['uv'][key]['FUV_brighter']
        b.plot(list(map(int,proj)),[100*x['system'] for x in proj.values()],ls=ls,marker='o',ms=4.5,color=col,label=lab)
    b.set(xticks=np.arange(22,26),xlim=(21.8,25.15),ylim=(0,71),ylabel='Model weight brighter than limit  (%)',xlabel='Hypothetical out-of-eclipse FUV limit  (AB)')
    b.legend(loc='upper left',ncol=2,columnspacing=1.)
    title(c,'C    Resolved field stars at two Gaia visits')
    sel=node[node.sep_arcsec<17]
    for key,off,col in [(821,-.13,blue),(1469,.13,cyan)]:
        tb=sel[abs(sel.target_btjd-key)<1].sort_values('sep_arcsec')
        assert len(tb)==4
        c.errorbar(np.arange(4)+off,100*tb.fractional_change,100*tb.corrected,fmt='o',color=col,label=f'G at BTJD {key}',capsize=3,ms=5)
    c.scatter(np.arange(4),100*tb.required_fractional_rise,color=orange,marker='D',label='Rise needed in TESS',s=30)
    c.axhline(0,color=gray,ls='--',lw=.9)
    c.set_xticks(range(4),[f'{sep:.2f}″\nG = {mag:.2f}' for sep,mag in zip(tb.sep_arcsec,tb.G)])
    c.set(xlim=(-.5,3.5),ylim=(-24,126),ylabel='Relative brightening  (%)')
    c.legend(loc='upper right')
    title(d,'D    Secondary eclipse timing is uncertain')
    tr=frame('timing')
    d.axvspan(-1.675,1.675,color=pale,alpha=.85)
    d.axvline(0,color=gray,lw=.8,ls='--')
    for col,key,lab in [(cyan,'logT','DA, log T'),(orange,'bright','DA if system FUV < 24')]:
        d.plot(tr.offset_hour,100*tr['full_'+key],color=col,label=lab)
    d.set(xlim=(-8,8),ylim=(-2,60),ylabel='Draws in full occultation  (%)',xlabel='Hours from 28 December 2026 at 01:37 UTC')
    d.legend(loc='upper left',ncol=2,columnspacing=.8)
    footer(f,'A and B compare assumptions within the local solution. C assumes repeatable, achromatic variability. D shades a 3.35 h interval at the median center. No UV eclipse was measured.')
with PdfPages(O/'multiwavelength.pdf',metadata={'CreationDate':None,'ModDate':None,'Title':'TIC 52869343 | Multiwavelength follow-up'}) as pdf:
    uvpage()
    gaia_page()
    constraints()

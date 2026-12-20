"""Draw the joint fit and independent follow-up diagnostics."""
import numpy as np
import pandas as pd
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Circle
from matplotlib.ticker import MaxNLocator
navy='#132f46'
teal='#00766e'
amber='#c45024'
light='#cce6e3'
gray='#607689'
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.labelcolor':navy,'axes.edgecolor':'#b0bec9','text.color':navy,
                     'xtick.color':gray,'ytick.color':gray,'legend.frameon':False,'pdf.fonttype':42})
def sheet(title,subtitle):
    fig,ax=plt.subplots(2,2,figsize=(12,8.65))
    fig.subplots_adjust(top=.81,left=.09,right=.964,bottom=.14,wspace=.28,hspace=.52)
    fig.text(.06,.943,'TIC 52869343     /     GAIA DR4 5583084926455785728     /     EXPLORATORY FOLLOW-UP',color=teal,weight='bold')
    fig.text(.06,.892,title,fontsize=21,weight='bold')
    fig.text(.06,.856,subtitle,fontsize=11,color=gray)
    for a in ax.ravel():a.grid(axis='y',color='#e2ebee',linewidth=.7);a.set_axisbelow(True)
    return fig,ax.ravel()
def name(a,label):
    a.set_title(label,loc='left',fontsize=12,weight='bold',pad=10)
def band(a,x,bands):
    _,lo,m,hi,_=bands
    a.fill_between(x,lo,hi,color=light,lw=0,zorder=2)
    a.plot(x,m,color=teal,lw=2,zorder=3)
def export(fig,file):
    fig.savefig(file+'.png',dpi=155)
    pdf.savefig(fig)
def data(case):
    return pd.read_csv(case+'_summary.csv').set_index('parameter')
def fit():
    d=np.load('bands.npz');p=float(d['P']);tc=float(d['t0'])
    fig,ax=sheet('A recurring brightening at foreground conjunction',
       f'{p:.6f} d orbit    /    8 TESS sectors    /    52 Gaia velocities    /    886 along-scan measurements in 101 transits')
    lc=pd.read_csv('wd_phot.csv')
    for i,k in enumerate(['primary','secondary']):
        a=ax[i];z=lc[lc.kind==k]
        x=((z.time-tc+.5*p-i*.5*p)%p-.5*p)*24
        y=(z.raw-z.baseline)*1e6
        for center in np.arange(-7.5,7.51,.75):
            m=abs(x-center)<.375
            if not m.any():continue
            w=z.error[m]**-2
            a.errorbar(w@x[m]/w.sum(),w@y[m]/w.sum(),1e6/w.sum()**.5,fmt='o',color=navy,ecolor=gray,ms=4.3,lw=1,zorder=5)
        a.axhline(0,color=gray,ls=':',lw=.9)
        band(a,d['grid']*24,d[k])
        a.set(xlim=(-7.9,7.9),ylim=(-1260,1840),ylabel='Relative flux (ppm)',xlabel='Time from '+('primary' if not i else 'half-period')+' ephemeris (h)')
        name(a,['A   Primary  /  11 windows','B   Secondary  /  11 windows'][i])
    a=ax[2]
    rv=pd.read_csv('raw/epoch_rv_valid.csv')
    a.errorbar(((rv.btjd_tdb-tc)/p)%1,rv.radial_velocity_kms,rv.radial_velocity_error_kms,fmt='o',color=navy,ecolor=gray,ms=3.7,lw=.8,zorder=4)
    band(a,d['phase'],d['RV'])
    a.set(xlabel='Orbital phase from primary',ylabel='Radial velocity (km/s)',xlim=(-.02,1.02))
    name(a,'C   Gaia epoch radial velocities')
    a=ax[3];al=pd.read_csv('wd_ast.csv')
    a.plot([-.27,.27],[-.27,.27],lw=2,color=teal)
    a.errorbar(al.model,al.observed,al.error,fmt='o',color=navy,ms=3.2,lw=.7,ecolor=gray)
    a.set(xlabel='Predicted orbital displacement (mas)',ylabel='Measured along scan (mas)',xlim=(-.27,.27),ylim=(-.37,.37))
    name(a,'D   Gaia astrometry  /  one point per transit')
    fig.text(.06,.034,'Green curves show the median DA prediction with the central 68% band at cycle 90. TESS bins span 45 min and retain correlated noise.\nError bars show white noise in A–C. Panel D uses one posterior draw after removing the linear nuisance terms and parallax.',fontsize=9,color=gray)
    export(fig,'joint')
def vet():
    fig,ax=sheet('Repetition, source position and companion mass',
        'Tests use the same TESS exposures. The mass comparison changes the assumed radius, flux and allowed mass of the companion.')
    a=ax[0];r=pd.read_csv('amplitudes.csv')
    name(a,'A   Fixed 3.6 h pulse template')
    a.axhline(0,color=gray,ls=':')
    for i,row in r.iterrows():
        a.errorbar(i,row.amp,row.err,fmt='o',color=teal if row.s<100 else amber,ms=5,capsize=3)
    a.set_xticks(range(len(r)),[str(int(s)) for s in r.s])
    a.set(xlabel='TESS sector in time order',ylabel='Peak amplitude (ppm)',ylim=(-720,3300))
    a.axvline(5.5,color=gray,ls='--',lw=.8)
    a=ax[1];name(a,'B   Joint position from 12 difference images')
    b=json.loads(Path('stack.json').read_text())
    star=pd.read_csv('raw/neighbors.csv')
    dx=(star.ra-star.ra.iloc[0])*3600*np.cos(np.deg2rad(star.dec.iloc[0]));dy=(star.dec-star.dec.iloc[0])*3600
    a.scatter(dx[1:],dy[1:],s=8+10*(21-star.phot_g_mean_mag[1:]),facecolors='none',edgecolors=gray,label='Gaia neighbors')
    a.scatter(0,0,marker='+',s=145,c=navy,zorder=5,label='Target')
    pt=b['all']['offset']
    a.add_patch(Circle(pt,b['all']['mock68_radius'],fc=light,ec=teal,alpha=.8,label='68% injection radius'))
    a.scatter(*pt,s=38,color=teal,zorder=6,label='Pulse')
    a.legend(fontsize=8.6,loc='center left',bbox_to_anchor=(.98,.5))
    a.set(xlabel='East offset (arcsec)',ylabel='North offset (arcsec)',xlim=(30,-30),ylim=(-25,29))
    a.set_aspect('equal',adjustable='box',anchor='W')
    a=ax[2];name(a,'C   Peak scores under sector phase rotations')
    for lim,color,text in [(56,teal,'Near conjunction'),(1024,gray,'All phases')]:
        vals=np.load(f'rotations{lim}.npy')
        a.hist(vals[1:],bins=np.arange(1.8,7.6,.16),density=True,color=color,alpha=.53,label=text)
    a.axvline(vals[0],color=amber,lw=2,label=f'Observed {vals[0]:.2f}')
    a.set(xlabel='Maximum local template S/N',ylabel='Probability density',xlim=(1.9,7.65))
    a.legend(fontsize=8.5,loc='upper left')
    a=ax[3];name(a,'D   Companion mass under two assumptions')
    for case,color,label in [('dark',amber,'Dark point lens'),('wd',teal,'DA white dwarf')]:
        samples=np.load(case+'_samples.npz')
        a.hist(samples['m2'],bins=np.arange(.85,1.761,.01),density=True,color=color,alpha=.52,label=label)
    a.axvline(1.30,color=navy,ls='--',lw=1.2,label='DA grid ceiling')
    a.set(xlabel='Companion mass (solar masses)',ylabel='Posterior density',xlim=(.92,1.7))
    a.legend(fontsize=9)
    fig.text(.06,.034,'Panel A uses formal white-noise errors. The stacked localization does not exclude unresolved blends.\nPanel C tests the weighted extraction on one target. The original survey statistic has a different control distribution.',fontsize=9,color=gray)
    export(fig,'checks')
with PdfPages('tic52869343.pdf') as pdf:
    fit()
    if Path('dark_samples.npz').exists():vet()

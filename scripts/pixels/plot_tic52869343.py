"""Render the compact TIC 52869343 evidence bundle without querying archives."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Circle
from matplotlib.ticker import MaxNLocator

BASE = Path(__file__).resolve().parents[2]/'results/tic52869343_pixels_20261219'
DARK, TEAL, GOLD, BLUE, GRAY = '#142b40', '#00786f', '#c25322', '#315c9e', '#526a7c'
plt.rcParams.update({'font.size':9, 'font.family':'DejaVu Sans', 'axes.spines.top':False,
                     'axes.spines.right':False, 'axes.edgecolor':'#acbbc7', 'text.color':DARK,
                     'axes.labelcolor':DARK, 'xtick.color':GRAY, 'ytick.color':GRAY,
                     'xtick.labelsize':8, 'ytick.labelsize':8, 'axes.titleweight':'bold',
                     'axes.titlecolor':DARK, 'axes.titlesize':11, 'pdf.fonttype':42})


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def arr(rows, *keys):
    return np.array([[float(row[k]) for row in rows] for k in keys])


def page(number, title, subtitle, footer):
    fig = plt.figure(figsize=(12.2, 9.4))
    fig.text(.055,.953,'SELECTION 5     /     TIC 52869343',size=10,weight='bold',c=TEAL)
    fig.text(.957,.953,f'GAIA DR4   5583084926455785728       •       {number} / 4',size=9,ha='right',c=GRAY)
    fig.text(.055,.906,title,size=19,weight='bold')
    fig.text(.055,.874,subtitle,size=10,c=GRAY)
    fig.text(.055,.028,footer,size=8.6,c=GRAY)
    return fig

def spatial(summary, rows, z):
    loc = summary['localization']['prf']
    rad = loc['radial_50_68_90_95_arcsec']
    east,north = loc['east_north_arcsec']
    fig = page(2,'Where is the variable light?',
        f"Peak offset (east, north)  =  ({east:+.1f}, {north:+.1f}) arcsec.    "
        f"Median offset for target injections  =  {rad[0]:.1f} arcsec.    White circles show Gaia sources.",
        'Positions are relative to the fitted field. Injection radii describe scatter under the adopted PRF. The closest catalogued star is 6.34 arcsec from the target at epoch 2017.5.')
    g = fig.add_gridspec(2,3,left=.072,right=.952,bottom=.152,top=.825,wspace=.32,hspace=.56)
    extent = [z['axis'][0]-1,z['axis'][-1]+1]*2
    vmax = max(abs(z['delta']).max(),abs(z['predicted']).max())
    observed = loc['east_north_arcsec']
    for i,(title,img) in enumerate([('Reference field',z['reference']),
                                    ('Difference image',z['delta']),
                                    ('Target PRF model',z['predicted']),
                                    ('Difference minus model',z['delta']-z['predicted']),
                                    ('Trial source position',z['score']),
                                    ('Target injections',None)]):
        ax = fig.add_subplot(g[i//3,i%3])
        ax.set_title(title,loc='left')
        if i==5:
            pts = z['positions']
            ax.scatter(*pts.T,s=5,c=TEAL,alpha=.075,linewidths=0,rasterized=True)
            for j in (1,3):
                ax.add_patch(Circle((0,0),loc['radial_50_68_90_95_arcsec'][j],ec=GRAY,
                                    lw=1,fc='none',ls='--' if j==3 else '-'))
            ax.scatter(*observed,marker='D',s=32,c=GOLD,edgecolors='white',lw=.6,zorder=5)
            ax.plot(0,0,'+',c=DARK,ms=9,mew=1.4)
            ax.set(xlim=(21,-21),ylim=(-21,21),aspect='equal')
            ax.text(.04,.94,'68% and 95% radii',va='top',transform=ax.transAxes,color=GRAY,fontsize=8)
            ax.text(.04,.04,'Observed',c=GOLD,transform=ax.transAxes)
        else:
            options = dict(cmap='RdBu_r',vmin=-vmax,vmax=vmax)
            label = 'ppm per pixel'
            size, ex = 55, extent
            if i==0:
                options = dict(cmap='cividis',vmin=0,vmax=.20)
                label = 'Flux / reference star'
            elif i==4:
                options = dict(cmap='viridis',vmin=0,vmax=7)
                size, ex, label = 34, [-64.05,64.05]*2, 'Local S/N'
            im=ax.imshow(img,extent=ex,origin='lower',**options)
            cax=ax.inset_axes([.03,-.253,.94,.045])
            cb=fig.colorbar(im,cax=cax,orientation='horizontal')
            cb.ax.xaxis.set_major_locator(MaxNLocator(5))
            cb.ax.tick_params(labelsize=7,length=2)
            cb.set_label(label,fontsize=8,labelpad=1)
            if i in (0,4):
                for r in rows[1:]:
                    xx, yy = float(r['east_arcsec']),float(r['north_arcsec'])
                    if max(abs(xx),abs(yy))<size:
                        ax.plot(xx,yy,'o',ms=4.5 if float(r['G'] or 99)<18 else 3.2,
                                mec='white',mew=.7,mfc='none',alpha=.9)
            ax.plot(0,0,'+',c='k' if i<4 else 'white',ms=11,mew=1.1)
            if i==4:
                ax.plot(*observed,'D',c=GOLD,ms=5,mec='white',mew=.6)
            ax.set(xlim=(size,-size),ylim=(-size,size))
        ax.set(xlabel='East (arcsec)',ylabel='North (arcsec)')
    return fig


def atlas(summary, rows, series, z, start):
    fig = page(3+start//6, 'Individual pulse windows',
          'White or black crosses mark the reference star. Images retain detector orientation. The orange line is the same common model in every row.',
          'Native photometry uses a local quadratic trend. Error bars show the nominal bin scale. S87 cycle 132 lacks a pre-event baseline and is excluded throughout.')
    g = fig.add_gridspec(6,5,left=.064,right=.951,bottom=.091,top=.804,
                         width_ratios=[1.02,1,1,1,3.5],hspace=.25,wspace=.14)
    for j in range(6):
        i = j+start
        r = rows[i]
        ax=fig.add_subplot(g[j,0])
        ax.axis('off')
        ax.text(.0,.77,f"S{r['sector']} · n={r['cycle']}",weight='bold',size=10)
        ax.text(.0,.46,f"{float(r['prf']):,.0f} ± {float(r['error']):.0f}",size=9,color=TEAL)
        ax.text(.0,.24,'ppm',color=GRAY,size=8)
        for k,(field,label) in enumerate([('reference','Reference'),('clean','Difference'),('residual','Residual')]):
            ax = fig.add_subplot(g[j,k+1])
            image = z[field+'_native'][i].reshape(9,9)
            if k:
                ax.imshow(image, origin='lower', cmap='RdBu_r', vmin=-550,vmax=550)
            else:
                ax.imshow(image, origin='lower', cmap='cividis')
            ax.plot(*z['center_native'][i],'+',ms=10,mew=1.2,c='white' if k==0 else DARK)
            ax.set(xticks=[],yticks=[])
            if not j:
                ax.set_title(label,size=9.5,pad=9)
        ax = fig.add_subplot(g[j,4])
        t,y,err = arr([p for p in series if p['cycle']==r['cycle']],'hours','ppm','noise')
        overlay(ax,summary,7.5)
        bin_points(ax,t,y/1000,err/1000,.75,7.5,size=3)
        ax.set(ylim=(-6,6),yticks=[-4,0,4],xticks=[-6,-3,0,3,6])
        if not j:
            ax.set_title('Target flux (ppt)   /   45 min bins',loc='left',size=10,pad=9)
        if j==5:
            ax.set_xlabel('Hours from conjunction')
        else:
            ax.tick_params(labelbottom=False)
    fig.text(.055,.059,'Difference and residual scale',color=GRAY,size=8)
    ax=fig.add_axes([.235,.056,.16,.013])
    ax.imshow(np.linspace(-1,1,101)[None,:],aspect='auto',cmap='RdBu_r')
    ax.set_axis_off()
    fig.text(.228,.056,'−550',size=7,ha='right')
    fig.text(.402,.056,'+550 ppm per pixel',size=7)
    return fig


def render(folder):
    summary = json.loads((folder/'summary.json').read_text())
    rows = [r for r in read(folder/'events.csv') if r['used']=='True']
    series = read(folder/'lightcurve.csv')
    sources = read(folder/'sources_prf.csv')
    with np.load(folder/'images.npz') as z, PdfPages(folder/'TIC52869343.pdf',
             metadata={'Title':'TIC 52869343  |  Selection 5 pixel review'}) as pdf:
        for name, fig in [('summary',overview(summary,rows,series,folder,z)),
                          ('field',spatial(summary,sources,z)),
                          ('early',atlas(summary,rows,series,z,0)),
                          ('late',atlas(summary,rows,series,z,6))]:
            pdf.savefig(fig,dpi=170)
            fig.savefig(folder/(name+'.png'),dpi=150)
            plt.close(fig)


def bin_points(ax, t, y, err, width, extent, color=TEAL, size=4):
    for left in np.arange(-extent,extent-.01*width,width):
        k = (t>=left)&(t<left+width)
        if not k.any():
            continue
        w = err[k]**-2
        ax.errorbar(np.average(t[k],weights=w),np.average(y[k],weights=w),
                    yerr=1/np.sqrt(w.sum()),fmt='o',ms=size,mew=.7,c=color,
                    elinewidth=.9,capsize=1.8,zorder=3)


def overlay(ax, summary, extent):
    h = summary['width_hours']/2
    x = np.linspace(-extent,extent,2001)
    model = np.where(abs(x)<h,.4+.6*np.sqrt(np.maximum(0,1-(x/h)**2)),0.)
    ax.axvspan(-h,h,fc=TEAL,alpha=.07)
    ax.plot(x,model*summary['primary']['height']/1000,c=GOLD,lw=1.45,zorder=2)
    ax.set_xlim(-extent,extent)


def overview(summary, rows, series, folder, data):
    p = summary['primary']
    fig = page(1,'A repeated pulse at the predicted conjunction',
        f"Period  {summary['period']:.6f} d      /      Epoch  BTJD {summary['t0']:.5f}      /      "
        f"Central crossing  {summary['width_hours']:.2f} h      /      "
        f"Peak  {p['height']:,.0f} ± {p['error']:.0f} ppm    (local S/N {p['snr']:.2f})",
        'The photometric ephemeris was selected on these data. Shifted trials overlap. Neither their counts nor the local S/N give a survey false-alarm probability.')
    g = fig.add_gridspec(3,2,left=.084,right=.956,bottom=.103,top=.815,wspace=.24,hspace=.64,
                         height_ratios=[1.16,1,1])
    ax = fig.add_subplot(g[0,0])
    ax.set_title('Stacked native photometry',loc='left')
    t, y, e = arr(series,'hours','ppm','noise')
    overlay(ax,summary,9)
    bin_points(ax,t,y/1000,e/1000,.5,9)
    ax.set(xlabel='Hours from the TESS pulse center',ylabel='PRF flux (ppt)',ylim=(-1.55,2.55))
    ax.text(.03,.88,'30 min bins',c=TEAL,transform=ax.transAxes)
    ax.text(.97,.88,'Fixed template',c=GOLD,ha='right',transform=ax.transAxes)
    ax = fig.add_subplot(g[0,1])
    ax.set_title('Individual conjunctions',loc='left')
    x = np.arange(len(rows))
    a, e, s = arr(rows,'prf','error','sector')
    ax.axhspan((p['height']-p['error'])/1000,(p['height']+p['error'])/1000,fc=TEAL,alpha=.12)
    ax.axhline(0,color=GRAY,ls=':',lw=.9)
    for ok,col in [(s<108,BLUE),(s>=108,TEAL)]:
        ax.errorbar(x[ok],a[ok]/1000,e[ok]/1000,c=col,fmt='o',ms=4,capsize=2,lw=1.2)
    ax.set_xticks(x,[f"{r['sector']}\n{r['cycle']}" for r in rows])
    ax.set(ylabel='Peak (ppt)',xlabel='Sector above, cycle below',ylim=(-.65,3.15))
    ax = fig.add_subplot(g[1,0])
    ax.set_title('Phase scan at the measured period',loc='left')
    offsets, values = arr([r for r in read(folder/'phase.csv') if r['n']!='0'],'shift_days','snr')
    ax.plot(offsets,values,lw=.9,c=BLUE)
    ax.axhline(0,color=GRAY,ls=':',lw=.8)
    ax.plot(0,p['snr'],'o',c=GOLD,ms=5)
    ax.set(xlabel='Shift from the measured epoch (d)',ylabel='Local S/N',xlim=(-8.4,8.4))
    ax = fig.add_subplot(g[1,1])
    ax.set_title('Fits with alternative assumptions',loc='left')
    tests = [('prf','PRF'),('quiet_sky','Omit S87, S110'),('ap1.1','1.1 px aperture'),
             ('ap2.1','2.1 px aperture'),('opposite','Phase 0.5')]
    points = [(name,summary['sensitivity'][k]) for k,name in tests]
    points += [('Gaia ephemeris',summary['gaia']['catalog'])]
    for j,(name,r) in enumerate(points):
        ax.text(-.61, j, name, va='center', fontsize=8.6)
        ax.errorbar(r['height']/1000, j, xerr=r['error']/1000,fmt='o',ms=4,lw=1.25,
                    capsize=2,c=TEAL if j!=4 else GOLD)
    ax.set(yticks=[],xlim=(-.65,1.65),ylim=(5.6,-.6),xlabel='Peak (ppt)')
    ax.axvline(0,ls=':',lw=1,c=GRAY,zorder=0)
    ax.spines['left'].set_visible(False)
    ax = fig.add_subplot(g[2,0])
    ax.set_title('Gaia radial velocities',loc='left')
    t, v, err = data['rv']
    x = ((t-summary['t0'])/summary['period']+.5)%1-.5
    ph = np.linspace(-.5,.5,401)
    rv = summary['gaia']['circular_rv']
    ax.plot(ph,rv['gamma']-rv['K']*np.sin(2*np.pi*ph),c=GOLD,lw=1.45)
    ax.errorbar(x,v,err,fmt='o',ms=3,c=BLUE,lw=.85)
    ax.axvline(0,c=GRAY,ls=':',lw=.8)
    ax.set(xlabel='Phase from the TESS pulse',ylabel='Velocity (km/s)',xlim=(-.5,.5))
    ax = fig.add_subplot(g[2,1])
    ax.set_title('Width sensitivity at fixed centers',loc='left')
    hours, snr = arr(read(folder/'width.csv'),'hours','snr')
    ax.plot(hours,snr,lw=1.5,c=TEAL)
    ax.axvline(summary['width_hours'],ls='--',c=GOLD,lw=1)
    ax.set(xlabel='Pulse duration (h)',ylabel='Local S/N',xlim=(1,8))
    ax.text(.97,.89,'Central crossing',c=GOLD,ha='right',transform=ax.transAxes)
    return fig


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--outdir',type=Path,default=BASE)
    render(parser.parse_args().outdir)

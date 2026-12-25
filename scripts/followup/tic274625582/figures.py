"""Render the event profiles, signed pixel maps and a six-page offline note."""
from datetime import datetime, timezone
import csv
import textwrap

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap
from scipy.ndimage import map_coordinates
import numpy as np

from measure import CAT, inputs, load_curve, measure, write

INK, DIM, BLUE, RED, LINE = '#172d46','#4e6374','#166b86','#b74329','#d7e0e4'
CM = LinearSegmentedColormap.from_list('change', [RED,'#fffdf7',BLUE])
TITLES = {'pulse':'Brightening','early':'Earlier dip','rear':'Predicted occultation'}
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.edgecolor':LINE,'text.color':INK,'axes.labelcolor':INK,
                     'xtick.color':DIM,'ytick.color':DIM,'axes.titleweight':'bold',
                     'axes.titlelocation':'left','axes.titlepad':10,'pdf.fonttype':42})


def read(stem):
    with (CAT/(stem+'.csv')).open() as f:
        return list(csv.DictReader(f))


def time_profiles(groups):
    result=[]
    for name in ('pulse','rear'):
        for q in groups[name]:
            m=q.model
            y=q.curve.y[m.ii]
            beta=np.linalg.lstsq(m.X,y,rcond=None)[0]
            y=y-m.X[:,m.signals.shape[1]:] @ beta[m.signals.shape[1]:]
            bins=np.floor(24*m.dt).astype(int)
            for hour in range(-14,14):
                take=bins==hour
                if take.any():
                    result.append(dict(center=name,sector=q.curve.s,hours=hour+.5,
                                       n=int(take.sum()),ppm=np.mean(y[take])))
    write(CAT,'hourly',result)
    return result


def profile(fig,rows,groups):
    for i,(name,origin) in enumerate([('pulse','Hours from predicted brightening'),
                                      ('rear','Hours from predicted occultation')]):
        ax=fig.add_axes([.104,.585-.485*i,.867,.295])
        label=('A    Brightening and earlier dip' if not i else 'B    Opposite conjunction')
        ax.set_title(label,fontsize=13)
        ax.text(.998,1.065,str(len(groups[name]))+' sectors',transform=ax.transAxes,ha='right',color=DIM)
        ax.axhline(0,color='#7e909e',lw=.9)
        ax.set(xlim=(-14,14),ylim=(-470,695),xticks=np.arange(-12,13,3),xlabel=origin,ylabel='Flux change (ppm)')
        ax.grid(axis='y',color=LINE,lw=.55,zorder=-2)
        for q in groups[name]:
            sample=[r for r in rows if r['center']==name and r['sector']==q.curve.s]
            ax.scatter([r['hours'] for r in sample],[r['ppm'] for r in sample],
                       s=6,alpha=.20,color='#6c8496',lw=0,clip_on=True)
        times=sorted({r['hours'] for r in rows if r['center']==name})
        for x in times:
            z=np.array([r['ppm'] for r in rows if r['center']==name and r['hours']==x])
            if len(z)<4:
                continue
            ax.errorbar(x,z.mean(),np.std(z,ddof=1)/np.sqrt(len(z)),
                        color=INK,capsize=2,lw=1,fmt='o',ms=4.6,zorder=3)
        for key in (['early','pulse'] if i==0 else ['rear']):
            dt=np.mean([q.row['btjd']-r.row['btjd'] for q,r in zip(groups[key],groups[name],strict=True)])*24
            half=groups[key][0].row['duration_h']/2
            col=BLUE if key=='pulse' else RED
            ax.axvspan(dt-half,dt+half,color=col,alpha=.10,lw=0)
            ax.text(dt,610,{'early':'Dip','pulse':'Pulse','rear':'Occultation window'}[key],
                    fontsize=10,ha='center',va='center',color=col,fontweight='bold')


def stamp(q):
    """Temporal difference per pixel, with a local plane and image gradients removed."""
    def contrast(m):
        return m.W[q.i] @ q.curve.pixels[m.ii] / m.norm[q.i]
    im=(contrast(q.model)-np.median([contrast(m) for m in q.cal.models],axis=0))*q.model.norm[q.i]
    ref=DATA[f's{q.curve.s}_ref'].reshape(9,9)
    y,x=np.indices(ref.shape)
    nuisance=np.stack([np.ones_like(x),x,y,*np.gradient(ref)],axis=-1).reshape(81,-1)
    return (im-nuisance@np.linalg.lstsq(nuisance,im,rcond=None)[0]).reshape(9,9)


def symbols(ax,xy):
    for (x,y),marker in zip(xy,['+','o','D']):
        ax.scatter([x],[y],marker=marker,s=65 if marker=='+' else 33,
                   **({'color':INK,'linewidths':1.7} if marker=='+' else
                      {'edgecolors':INK,'facecolors':'none','linewidths':1.25}),zorder=5)


def pixels(fig,groups):
    rows=read('maps')
    for i,key in enumerate(TITLES):
        qs=groups[key]
        sky=np.arange(-60,61,3)
        coords=np.stack(np.meshgrid(sky,sky),axis=-1)
        diffs,weights,pos=[],[],[]
        for q in qs:
            k=f's{q.curve.s}_'
            loc=DATA[k+'positions'][0]+coords@np.linalg.inv(DATA[k+'sky']).T
            interp=map_coordinates(stamp(q),np.moveaxis(loc[:,:,::-1],2,0),order=1,cval=np.nan)
            diffs.append(interp)
            weights.append(1/q.row['error']**2)
            pos.append(DATA[k+'offset'])
        xy=np.mean(pos,axis=0)
        w=np.array(weights)[:,None,None]*np.isfinite(diffs)
        value=np.nansum(w*diffs,axis=0)/w.sum(axis=0).clip(min=1e-14)
        for j,(img,span,lim) in enumerate([(value,61.5,85),
              (np.array([float(r['score']) for r in rows if r['event']==key]).reshape(21,21),31.5,6)]):
            x=.072+i*.286
            y=.555-.443*j
            ax=fig.add_axes([x,y,.252,.368])
            if j==0:
                ax.set_title(TITLES[key],loc='center',fontsize=11.8)
            view=ax.imshow(img,origin='lower',extent=[-span,span,-span,span],cmap=CM,vmin=-lim,
                           vmax=lim,interpolation='nearest' if j==0 else 'bilinear')
            ax.invert_xaxis()
            symbols(ax,xy)
            ax.tick_params(labelsize=9)
            ax.set_xticks([-40,0,40] if not j else [-20,0,20])
            ax.set_yticks(ax.get_xticks())
            if not i:
                ax.set_ylabel('North (arcsec)',fontsize=10)
            if j:
                ax.set_xlabel('East (arcsec)',fontsize=10)
            if i==2:
                bar=fig.colorbar(view,cax=fig.add_axes([.91,y+.01,.013,.34]))
                bar.ax.tick_params(labelsize=9)
                bar.set_label('ppm per pixel' if not j else 'Signed PRF score',fontsize=10)
    fig.text(.49,.013,'+   TIC 274625582          ○   8.33″ neighbor          ◇   11.15″ neighbor',
             fontsize=10.5,ha='center',color=INK)


def phases(fig):
    rows=read('phase_scan')
    for i,h in enumerate((4,7)):
        ax=fig.add_axes([.102,.674-.294*i,.87,.21])
        sub=[r for r in rows if float(r['width_h'])==h and r['product']=='PRF4']
        x,y=np.array([(float(r['phase']),float(r['z'])) for r in sub]).T
        ax.plot(x,y,lw=.82,color=BLUE)
        ax.axhline(0,color=DIM,lw=.6)
        ax.axvline(.50037269,color=RED,ls='--',lw=1.4)
        j=y.argmin()
        ax.scatter(x[j],y[j],color=RED,zorder=5,s=25)
        ax.text(x[j]+.013,-5.5,f'{x[j]:.4f}',color=RED,fontsize=10)
        ax.set(xlim=(0,1),ylim=(-7.3,7.3),ylabel='Signed score',xticks=np.arange(0,1.01,.1))
        ax.text(.99,.90,str(h)+' h box',ha='right',va='top',transform=ax.transAxes,fontsize=10)
        if not i:
            ax.set_title('A    Full orbit at the pulse period',fontsize=12)
            ax.text(.512,5.2,'Predicted occultation',color=RED,fontsize=9)
        else:
            ax.set_xlabel('Orbital phase from the pulse')
    ax=fig.add_axes([.102,.092,.87,.164])
    prof=read('rear_profile')
    for key,color,label in [('PRF4',INK,'Pixel fit'),('QLP_corrected',BLUE,'QLP'),
                            ('TESS-SPOC_PDC',RED,'TESS-SPOC')]:
        xy=sorted((float(r['shift_h']),float(r['ppm'])) for r in prof if r['product']==key)
        ax.plot(*zip(*xy),color=color,label=label,lw=1.7)
    ax.axhline(0,color=DIM,lw=.6)
    ax.axhline(-200,color=RED,ls='--',lw=1)
    ax.axvline(0,color=DIM,lw=.8,ls=':')
    ax.set(xlabel='Offset from predicted occultation (hours)',ylabel='Flux (ppm)',
           xlim=(-6.7,6.7),ylim=(-255,290),yticks=[-200,0,200])
    ax.set_title('B    Rear timing allowed by Gaia',fontsize=12)
    ax.legend(ncol=3,frameon=False,fontsize=9,loc='lower right',bbox_to_anchor=(1,1.01))


def page(number, title):
    f=plt.figure(figsize=(8.27,11.69),facecolor='white')
    f.text(.069,.951,'TIC 274625582    /    GAIA DR4 × TESS',fontsize=10,color=BLUE,weight='bold')
    f.text(.929,.951,'25 DEC 2026     /     %02d'%number,fontsize=9,color=DIM,ha='right')
    f.add_artist(plt.Line2D([.069,.93],[.938,.938],lw=.8,color=LINE))
    f.text(.069,.894,title,fontsize=18,weight='bold')
    f.text(.069,.037,'Gaia DR4 1419782601691058304    ·    Selection 6    ·    Provisional self-lensing candidate',
           fontsize=8.8,color=DIM)
    return f


def paragraph(f,y,content,width=92):
    for line in textwrap.wrap(content,width,break_long_words=False):
        f.text(.072,y,line,fontsize=10.1,va='top')
        y-=.0176
    return y-.014


def montage(pdf,num,event,visits):
    f=page(num,TITLES[event]+'   /   individual difference images')
    paragraph(f,.862,'Each 9 × 9 panel shows a detector in its native orientation. Blue marks excess light and red marks missing light. The plus marks the target. The circle and diamond mark the two nearby Gaia stars. All times are BTJD.')
    for i,q in enumerate(visits):
        x,y=.083+(i%3)*.298,.594-(i//3)*.22
        ax=f.add_axes([x,y,.229,.162])
        im=ax.imshow(stamp(q),origin='lower',cmap=CM,vmin=-150,vmax=150,interpolation='nearest')
        symbols(ax,DATA[f's{q.curve.s}_positions'])
        ax.set(xticks=[],yticks=[],xlim=(-.5,8.5),ylim=(-.5,8.5))
        ax.set_title('S%d    %.4f'%(q.curve.s,q.row['btjd']),fontsize=10.2,loc='center',pad=6)
        ax.set_xlabel('%+.0f ± %.0f ppm'%(q.row['ppm'],q.row['error']),fontsize=9)
    cb=f.colorbar(im,cax=f.add_axes([.23,.087,.54,.012]),orientation='horizontal')
    cb.set_label('Difference (ppm of nominal target light per pixel)',fontsize=9)
    cb.ax.tick_params(labelsize=8)
    pdf.savefig(f)
    plt.close(f)


def main():
    groups={name:[] for name in TITLES}
    for s in DATA['sectors']:
        for v in measure(load_curve(DATA,s,'PRF4'),DATA['rear'][48]):
            groups[v.row['event']].append(v)
    hourly=time_profiles(groups)
    panels=[
        ('profiles',lambda f:profile(f,hourly,groups),'Is there a 200 ppm eclipse?',[
          'The earlier dip lies 4.8–5.5 hours before the pulse. When both windows are fitted together, nine sectors give a dip of −148 ± 56 ppm and a brightening of +276 ± 51 ppm. Excluding Sector 80 gives −109 ± 60 ppm for the dip.',
          'The earlier search selected a negative template on these data (−227 ± 62 ppm). Predicting its times from other seasons gave +56 ± 64 ppm. A fit at selected times overstates the evidence for recurrence.',
          'The companion should pass behind the star about 20.39 days after the pulse. Six well-covered windows give −9 ± 62 ppm there. No eclipse is established. The two timings test different hypotheses.',
          'Dots show hourly means after local trend and field subtraction. Bars give the standard error across sectors. The shaded boxes are measured jointly in A and separately in B. The time series use the same TESS observations as the original search.']),
        ('pixels',lambda f:pixels(f,groups),'Can the images identify the source?',[
          'The upper panels show stacked differences after a local plane and two image gradients were removed. Individual frames were rotated onto a common sky grid. Interpolation aids display only.',
          'The lower panels fit the TESS pixel response function at each trial position in the original detector coordinates. East is left. The scores are signed flux divided by a local error scale. The score map is not a position probability distribution.',
          'The earlier dip reaches its lowest score 3 arcsec south of the target. Its score at the target is −2.67. Neighbor responses correlate with the target response at 0.90–0.92. The maps cannot securely identify the host. The rear minimum lies at the edge of the grid.',
          'Pages 4–6 show every retained image. The values below the stamps are response fits using the reference noise model. The color maps show the spatial contrasts.']),
        ('phases',phases,'Other timings and instrumental checks',[
          'The strongest 7 h dimming occurs at phase 0.2664. The pixel fit gives −264 ± 47 ppm, but corrected QLP and TESS-SPOC give +13 ± 45 and +7 ± 39 ppm. Sector 73 has the largest impact. The 4 h minimum at phase 0.0286 coincides with a strong pointing excursion in Sector 80.',
          'The same scans on 4,096 independent circular shifts of the sectors produce equally deep minima in about 1.9% (7 h) and 17.6% (4 h) of trials. These are conditional comparisons at one period, with no correction for the initial search or multiple widths.',
          'Panel B uses 73 archived trajectories at fixed pulse timing and Gaia Δχ² ≤ 9. The deepest pixel value is −79 ± 61 ppm. Coverage changes across the scan. The horizontal dashed line marks −200 ppm.',
          'Injecting a −200 ppm box at the nominal rear timing into control windows gives a median of −200 ppm and a 16th–84th percentile range of −274 to −129 ppm. This checks the fixed measurement procedure, conditional on coverage and shape.'])]
    with PdfPages(CAT/'tic274625582_eclipses.pdf',metadata={
          'Title':'TIC 274625582 — Eclipse and pixel checks','CreationDate':datetime(2026,12,25,tzinfo=timezone.utc)}) as pdf:
        for index,(name,draw,title,lines) in enumerate(panels,1):
            fig=plt.figure(figsize=(10.6,7.6),facecolor='white')
            draw(fig)
            fig.savefig(CAT/(name+'.png'),dpi=180)
            plt.close(fig)
            f=page(index,title)
            ax=f.add_axes([.038,.393,.924,.471])
            ax.axis('off')
            ax.imshow(plt.imread(CAT/(name+'.png')))
            y=.373
            for text in lines:
                y=paragraph(f,y,text)
            assert y>.034,(name,y)
            pdf.savefig(f)
            plt.close(f)
        for i,key in enumerate(TITLES,4):
            montage(pdf,i,key,groups[key])


if __name__=='__main__':
    DATA=inputs()
    main()

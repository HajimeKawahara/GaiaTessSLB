"""Render points and image diagnostics from the small, frozen MCEG inputs."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from hashlib import sha256
from snapshot import display_file, load_catalog
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle, Circle
from matplotlib.ticker import MaxNLocator, StrMethodFormatter

DOC = Path(__file__).resolve().parent
ROOT = DOC.parent
DEST = DOC/'_static/plots'
INK, BLUE, TEAL, RED, GREY = '#152f49','#296aa0','#007868','#b54c23','#50677c'
COLORS = [BLUE,RED,TEAL,'#844996','#b08000','#c43866','#5e7939','#303342']
plt.rcParams.update({'font.size':9,'axes.titlesize':11,'axes.titleweight':'bold','axes.titlepad':9,
                     'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#bdcdd6',
                     'axes.labelcolor':GREY,'text.color':INK,'xtick.color':GREY,'ytick.color':GREY,
                     'xtick.labelsize':8.5,'ytick.labelsize':8.5,'axes.formatter.useoffset':False,
                     'axes.grid':True,'axes.axisbelow':True,'grid.color':'#e7eff2','grid.linewidth':.6})


def save(fig, name):
    fig.savefig(DEST/(name+'.png'),dpi=153,facecolor='white')
    plt.close(fig)


def canvas(n, height, width=11):
    return plt.subplots(1,n,figsize=(width,height),layout='constrained')


def sky(obj, d):
    loc = obj['centroids']
    available = any('offset' in m for m in loc)
    fig, ax = canvas(3,3.85) if available else canvas(1,3.8,4)
    ax = np.atleast_1d(ax)
    ax[0].grid(False)
    ax[0].imshow(d['field'],extent=(-160.5,159.5,-159.5,160.5),origin='lower',cmap='gray')
    ax[0].set_title('2MASS  /  J band')
    ax[0].plot([-137,-116],[-125]*2,lw=2,color='#58e2ca')
    ax[0].text(-138,-112,'21″',color='#94fce2',weight='bold')
    for i,(a,lim) in enumerate(zip(ax,[155,155,35])):
        if i<2:
            a.add_patch(Rectangle((-35,-35),70,70,fill=False,ls='--',ec='#58e2ca' if i==0 else INK,lw=1))
        if i:
            a.set_title('Centroid offsets' if i==1 else 'Central 70″')
            a.axhline(0,c='#8da0af',lw=.7)
            a.axvline(0,c='#8da0af',lw=.7)
            for n,m in enumerate(loc):
                if 'offset' not in m:continue
                color=COLORS[n%8]
                a.scatter(*d['mock'+str(n)].T,color=color,alpha=.23,s=6,lw=0)
                a.scatter(*m['offset'],edgecolor=color,facecolor='none',marker='^vsoD'[n//8],lw=1.4,s=68,zorder=4)
        a.set(xlim=(-lim,lim),ylim=(-lim,lim),aspect='equal',xlabel='East (arcsec)')
        a.set_xticks([-120,-60,0,60,120] if i<2 else [-30,-15,0,15,30])
        a.set_yticks(a.get_xticks())
    ax[0].set_ylabel('North (arcsec)')
    save(fig,obj['tic_id']+'-field')


def slb(obj,d,*,compact=False):
    if compact:
        fig, grid=plt.subplots(2,2,figsize=(5.0,4.6),layout='constrained')
        axes=grid.ravel()
    else:
        fig, axes=canvas(4,2.85,12)
    for a,key,title in zip(axes,['primary','secondary'],['Primary pulse','Secondary eclipse']):
        t,y,_=d[key].T
        b,z,e=d[key+'_bins'].T
        a.scatter(t*24,y,s=2,c='#a2b6c5',alpha=.38,lw=0)
        a.errorbar(b*24,z,yerr=e,fmt='.',ms=4,c=INK,elinewidth=.75)
        a.set(xlim=(-8,8),xlabel='Hours from center',ylabel='Flux (ppm)',title=title)
        a.set_xticks([-8,-4,0,4,8])
    for a,key,xlabel,ylabel,title in zip(axes[2:],['al','rv'],['BTJD','Orbital phase'],
            ['Along scan (mas)','RV (km/s)'],['Gaia astrometry','Gaia velocities']):
        x,y,e=d[key].T
        a.errorbar(x,y,yerr=e,fmt='o',color=TEAL,ms=3,elinewidth=.8)
        a.set(xlabel=xlabel,ylabel=ylabel,title=title)
        a.xaxis.set_major_locator(MaxNLocator(4))
    save(fig,obj['tic_id']+('-points-compact' if compact else '-points'))


def event(obj,d,i,r):
    tic=obj['tic_id']
    q=str(i)
    fig, axes=plt.subplots(1,5,figsize=(12,2.68),width_ratios=[1.15,1.15,1.15,.76,.76],layout='constrained')
    t,y=d['sector'+q].T
    h,flux,sap=d['local'+q].T
    axes[0].scatter(t,y/1e3,c=BLUE,s=2,lw=0)
    axes[0].axvline(0,c=RED,lw=1,ls='--')
    axes[0].set(title='Sector '+r['sector'],xlabel='Days',ylabel='Flux (ppt)')
    axes[1].scatter(h,flux/1e3,s=6,c=BLUE,lw=0)
    axes[1].set(title='Native cadence',xlabel='Hours')
    if np.isfinite(sap).all() and r['flux_column']!='SAP_FLUX':
        v,z,title=h,sap-np.median(sap),'Aperture' if r['product']=='TESScut aperture' else 'SAP'
    else:
        v,z=d['aperture'+q].T
        title='Cutout aperture'
    axes[2].scatter(v,z/1e3,s=6,c=TEAL,lw=0)
    axes[2].set(title=title,xlabel='Hours',xlim=axes[1].get_xlim())
    for a in axes[:3]:
        a.yaxis.set_major_locator(MaxNLocator(5))
        a.xaxis.set_major_locator(MaxNLocator(5))
    for a,key,title in zip(axes[3:],['median_image','delta'],['Median','Difference']):
        x=d[key+q]
        a.grid(False)
        if key=='delta':
            level=np.nanmax(abs(x))
            a.imshow(x,origin='lower',cmap='RdBu_r',vmin=-level,vmax=level)
        else:
            a.imshow(np.arcsinh((x-np.nanmedian(x))/max(1,np.nanpercentile(x,80)-np.nanmedian(x))),origin='lower',cmap='viridis')
        a.add_patch(Circle(d['target'+q],1.6,ec='white' if key!='delta' else INK,fc='none',lw=1))
        a.set(title=title,xticks=[],yticks=[])
    save(fig,r['review_id']+'-event')
    if 'frames'+q not in d:
        return
    track_images(d['frames'+q],d['target'+q],r['review_id'],float(r['duration_days']))


def track_images(frames, target, code, duration):
    if len(frames)==19:
        fig,grid=plt.subplots(2,10,figsize=(12,2.95),layout='constrained')
        aa=grid.flatten()
        aa[-1].set_axis_off()
        offsets=np.arange(-9,10)/4
    else:
        fig,aa=canvas(9,1.55,12)
        offsets=np.arange(-4,5)*2.1/9
    limit=max(np.nanpercentile(abs(frames),99.6),1e-6)
    def strip(fig, axes, suffix):
        for a,frame,offset in zip(axes,frames,offsets):
            a.grid(False)
            a.imshow(frame,origin='lower',cmap='RdBu_r',vmin=-limit,vmax=limit)
            a.plot(*target,marker='+',color=INK,mew=.95,ms=8)
            a.set(xticks=[],yticks=[],xlabel=f"{offset*duration*24:+.1f} h")
        save(fig,code+suffix)
    strip(fig,aa,'-track')
    if len(frames)==9:
        mobile,grid=plt.subplots(3,3,figsize=(4.8,5.5),layout='constrained')
        strip(mobile,grid.flat,'-track-mobile')


def candidate(obj,d):
    sec,cycle,_,value,err,drop=d['windows'].T
    x=np.arange(len(value))
    fig,a=canvas(1,3.25)
    a.axhline(0,color=GREY,lw=.8)
    for m,col,label in [(drop==0,BLUE,'Retained'),(drop==1,RED,'Moving source · omitted')]:
        if m.any():
            a.errorbar(x[m],value[m],yerr=err[m],fmt='o',ms=5,color=col,capsize=3,label=label)
    mean,sigma=obj['search_mean_ppm'],obj['search_error_ppm']
    a.axhspan(mean-sigma,mean+sigma,color=TEAL,alpha=.12)
    a.axhline(mean,color=TEAL,lw=1.4,label='Weighted mean ± 1σ')
    a.set(xticks=x,xticklabels=[f'S{int(s)}\n{int(c)}' for s,c in zip(sec,cycle)],
          xlabel='Sector and search cycle',ylabel='Fitted brightening (ppm)')
    a.legend(ncol=3,loc='lower center',bbox_to_anchor=(.5,1),frameon=False)
    save(fig,obj['tic_id']+'-windows')
    if 'crossing' in d:
        track_images(d['crossing'],d['crossing_target'],obj['tic_id'],obj['crossing_days'])


def variable(obj,d):
    if 'matched' in d:
        dt,pdc,sap=d['matched'].T
        fig,axes=canvas(2,2.8)
        for a,y,name in zip(axes,[pdc,sap],['PDCSAP','SAP']):
            use=abs(dt)<2.6
            a.scatter(dt[use],y[use],c=BLUE,alpha=.38,s=4,lw=0)
            for center in np.arange(-2.5,2.6,.1):
                mask=abs(dt-center)<.05
                if mask.sum()>=3:
                    a.scatter(center,np.median(y[mask]),s=11,c=INK,lw=0)
            a.set(xlim=(-2.6,2.6),xlabel='Days from selected brightening',ylabel='Flux (ppm)',title=name)
        save(fig,obj['tic_id']+'-points')
        return
    phase,flux=d['orbital_points'].T
    period=obj['period_days']
    c=0 if obj['tic_id']!='20227700' else 8.45344422592234/period
    fig,axes=canvas(2,2.8)
    for i,a in enumerate(axes):
        delta=((phase-c*i+.5)%1-.5)*period
        window = [min(4,period*.25),.85][i]
        use=abs(delta)<window
        a.scatter(delta[use],flux[use]/1000,c=BLUE,alpha=.55,s=3,lw=0)
        a.set(title=('Shallower eclipse' if i and c else obj['phase_zero'])+('  /  detail' if i and not c else ''),
              xlabel='Days from center',ylabel='Flux (ppt)',xlim=(-window,window))
    save(fig,obj['tic_id']+'-points')


def velocity(obj, d):
    t,y,err=d['rv'].T
    phase=((t-obj['epoch_btjd'])/obj['period_days']+.5)%1-.5
    fig,a=canvas(1,2.8,10.7)
    a.errorbar(phase,y,yerr=err,fmt='o',ms=4,color=TEAL,elinewidth=1,capsize=1.5)
    a.axvline(0,color=RED,ls='--',lw=1.1)
    a.set(xlim=(-.51,.51),xlabel='Orbital phase from tested brightening',
          ylabel='Radial velocity (km/s)',title='Gaia DR4   /   radial velocities')
    save(fig,obj['tic_id']+'-rv')


def aperture_test(obj,d):
    fig,ax=canvas(1,3.42,10.7)
    x=np.arange(4)
    ax.axvspan(.58,1.42,color='#fff2de',zorder=-1)
    ax.axhline(0,c=INK,lw=.8)
    for values,dx,label,color,marker in zip(d['aperture_test'],[-.18,0,.18],
            ['PDCSAP','SAP','2.5-pixel aperture'],[BLUE,TEAL,RED],['o','s','D']):
        sec,t,y,scatter=values.T
        ax.errorbar(x+dx,y,yerr=scatter,fmt=marker,color=color,ms=5,elinewidth=1.1,capsize=3,label=label)
    ax.set(xticks=x,xticklabels=['Sector 15','Sector 22 (discovery)','Sector 48','Sector 75'],
           ylabel='Fitted height (ppm)',title='TIC 165313195   /   four tested windows')
    ax.legend(loc='upper right',frameon=False,ncol=3,fontsize=9)
    ax.margins(y=.22)
    save(fig,obj['tic_id']+'-apertures')


def phase_plot(obj,d):
    fig,a=canvas(1,2.56,10.7)
    x,y,n=d['fold'].T
    a.scatter(x,y,color=BLUE,s=11,lw=0)
    a.set(xlim=(-.51,.51),xticks=np.arange(-.5,.51,.1),xlabel='Orbital phase',ylabel='Mean flux (ppm)')
    a.xaxis.set_major_formatter(StrMethodFormatter('{x:.1f}'))
    a.yaxis.set_major_locator(MaxNLocator(5))
    save(fig,obj['tic_id']+'-phase')


def render(item):
    obj, base = item
    p = display_file(base,obj)
    assert sha256(p.read_bytes()).hexdigest()==obj['display_sha256']
    with np.load(p,allow_pickle=False) as f:
        d = dict(f)
    sky(obj,d)
    phase_plot(obj,d)
    if obj['category']=='SLB':
        slb(obj,d)
        slb(obj,d,compact=True)
    elif obj['category'] in ('Variable','Hold','SLC'):
        variable(obj,d)
        if obj['category']=='SLC':
            candidate(obj,d)
        if 'rv' in d:
            velocity(obj,d)
        if 'aperture_test' in d:
            aperture_test(obj,d)
    else:
        for i,r in enumerate(obj['events']):
            event(obj,d,i,r)

def sector105(record,base):
    rows=record['sector105']
    f={}
    for name,h in record['sector105_arrays'].items():
        path=base/name
        assert sha256(path.read_bytes()).hexdigest()==h
        with np.load(path,allow_pickle=False) as archive:
            assert not f.keys() & set(archive.files)
            f.update(archive)
    assert len(f)==len(record['shared_events'])
    with plt.rc_context():
        fig,axes=plt.subplots(2,2,figsize=(10.7,5.1),layout='constrained',sharey=True,sharex=True)
        for cam,a in enumerate(axes.flat,1):
            curves=[]
            for r in rows:
                if not r['member'] or r['camera']!=cam:continue
                t,y,_,_=f['s'+r['tic_id']]
                sides=(abs(t)>4)&(abs(t)<12)
                x=t[abs(t)<6]
                z=(y[abs(t)<6]-np.polyval(np.polyfit(t[sides],y[sides],1),x))/1e3
                curves.append((x,z))
                a.plot(x,z,'.-',ms=2.2,alpha=.37,c=BLUE,lw=.9)
            assert np.ptp(np.array(curves)[:,0],axis=0).max()<.05
            a.plot(*np.median(curves,axis=0),'o-',ms=3,lw=1.55,c=INK)
            a.axvspan(-1.5,1.5,color=TEAL,alpha=.07)
            a.set(title=f'Camera {cam}   /   {len(curves)} stars',xlim=(-6,6))
            if cam>2:a.set_xlabel('Hours from BTJD 4231.42')
            if cam%2:a.set_ylabel('Flux (ppt)')
        save(fig,'sector105')
    fig,axes=canvas(2,2.95,10.7)
    for a,subset,title in [(axes[0],[x for x in rows if x['product']=='TESScut aperture' and not x['member']],'Other TESScut targets'),
                           (axes[1],[x for x in rows if x['product']=='SPOC'],'SPOC targets')]:
        for key,label,c in [('aperture','Aperture',BLUE),('prepared','Prepared',RED)]:
            for j,n in enumerate([24,12,0]):
                values=[r[f'{key}_{n}h']/1e3 for r in subset if r[f'{key}_{n}h'] is not None]
                x=j+(-.1 if key=='aperture' else .1)
                lo,mid,hi=np.percentile(values,[25,50,75])
                a.errorbar(x,mid,yerr=[[mid-lo],[hi-mid]],fmt='o',ms=6,c=c,capsize=4,lw=1.55,label=label if not j else None)
        a.set(title=f'{title}   /   {len(subset)}',xticks=[0,1,2],xticklabels=['−24 h','−12 h','Event'],
              ylabel='Contrast (ppt)',ylim=(-1.3,3.4),xlim=(-.5,2.5))
        a.axhline(0,c=GREY,lw=.6)
        a.legend(loc='upper left',frameon=False)
    save(fig,'sector105-comparison')


if __name__=='__main__':
    DEST.mkdir(parents=True,exist_ok=True)
    rec=load_catalog()
    base=ROOT/rec['display_directory']
    sector105(rec,base)
    with ProcessPoolExecutor(10) as pool:
        list(pool.map(render,[(r,base) for r in rec['objects']]))
    print('Rendered',len(rec['objects']),'objects')

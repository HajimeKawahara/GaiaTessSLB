"""Check the two conjunctions in TIC 63082902 at the literature ephemeris."""
import json
import numpy as np
import matplotlib.pyplot as plt
from scripts.search.selection5_repeat import (pv,get_pixels,images,stack,OUT,read,ROOT,dump,
                                              template,get,write_table,clean)
from scripts.search.selection5_localization import difference,locate
from scripts.search.selection4_epoch import fore,test
from scripts.search.expand_compact import RSUN_AU

sid='668547707285277440'
cache=OUT/'followup'/sid
dest=cache/'clean'
# Asteroid (71543) crossed the line of sight at the first S46 pulse.
excluded=json.loads((ROOT/'mceg/evidence/20261220/tic63082902/pixels/asteroid.json').read_text())
event=json.loads((OUT/'screen/targets'/(sid+'.json')).read_text())['periodic']

# Motherway et al. 2026, Table 2, https://arxiv.org/html/2601.14378v1
# Use the spectroscopic period and e, omega, with their measured occultation epoch.
from scripts.search.selection4_epoch import fore
p0=10.29862
ec=.01643
om=np.deg2rad(325.)
ts=3266.8142
delta=(fore(p0,ec,om-np.pi)-fore(p0,ec,om))%p0
epoch=ts-delta-73*p0
axis=((.66+1.08)*(p0/365.25)**2)**(1/3)
axis_front=axis*(1-ec**2)/(1+ec*np.sin(om))
b=axis_front*np.cos(np.deg2rad(89.25))/(RSUN_AU*.67)
duration=p0/np.pi*.67*RSUN_AU/axis*np.sqrt(1-b**2)*np.sqrt(1-ec**2)/(1+ec*np.sin(om))
ppm=1e6*(.0036505*1.08*axis_front-(.0091577*1.54)**2)/.67**2

def short_baseline(data,epoch,width,ap='1.1',window=.35):
    rows=[]
    for s,t,d in data:
        for n in np.unique(np.rint((t-epoch)/p0).astype(int)):
            center=epoch+n*p0
            if s==46 and abs(center-excluded['center_btjd'])<.05:continue
            mask=abs(t-center)<window
            x=t[mask]-center
            y=d[ap][mask]
            h=template(x,0,width)
            valid=(h>0)
            if valid.sum()<9 or (x<-.65*width).sum()<9 or (x>.65*width).sum()<9: continue
            A=np.stack([x*0+1,x,x*x,h],axis=1)
            b=np.linalg.lstsq(A,y,rcond=None)[0]
            scale=np.std((y-A@b)[~valid],ddof=3)
            err=scale*np.sqrt(np.linalg.inv(A.T@A)[-1,-1])
            rows.append(dict(sector=s,center=center,cycle=int(n),height=1e6*b[-1],
                                                                        error=1e6*err,baseline=b[:3].tolist()))
    return rows

def panel(ax,ss,epoch0,width,title,color):
    rows=short_baseline(ss,epoch0,width)
    x=[];y=[];w=[]
    for r in rows:
        s,t,d=next(item for item in ss if item[0]==r['sector'])
        dt=t-r['center']
        idx=abs(dt)<.25
        a,v,q=r['baseline']
        x.extend(dt[idx]*24)
        y.extend(1e3*(d['1.1']-a-v*dt-q*dt**2)[idx])
        w.extend(np.full(idx.sum(),r['error']**-2))
    x,y,w=map(np.asarray,[x,y,w])
    ax.scatter(x,y,s=5,alpha=.24,edgecolors='none',c='#748795')
    for center in np.arange(-5.875,6.,.25):
        keep=abs(x-center)<.125
        if keep.sum()<3:continue
        z=np.average(y[keep],weights=w[keep])
        error=np.sqrt(np.average((y[keep]-z)**2,weights=w[keep])/(keep.sum()-1))
        ax.errorbar(center,z,error,fmt='o',color=color,ms=3,lw=.9)
    ax.axvspan(-width*12,width*12,color=color,alpha=.1)
    ax.axhline(0,color='#596779',lw=.8)
    ax.set(xlim=(-5.8,5.8),ylim=(-6,5.5),xlabel='Hours from predicted conjunction',ylabel='Relative flux (ppt)')
    ax.set_title(title,loc='left',weight='bold',fontsize=11)
    return rows


def run():
    dest.mkdir(exist_ok=True,parents=True)
    pv.PIX=cache/'pixels'
    pv.PIX.mkdir(parents=True,exist_ok=True)
    get.SID=sid
    get.OUT=get.RAWOUT=cache
    assert get.fetch('epoch_rv','EPOCH_PARAMETERS_RVS_SINGLE','CSV')['complete']
    source=next(r for r in read(OUT/'archive/rv_main_13_14.csv') if r['source_id']==sid)
    if not (cache/'rv_phase_check.json').is_file():
        test(dict(source_id=sid,ref_epoch=source['ref_epoch'],**{'sb1_'+k:v for k,v in source.items()}),dict(event,kind='periodic'))
    for path in sorted((OUT/'sectors').glob(sid+'_s*.json')):
        get_pixels(path,sid,event['center_btjd'],event['period_days'],event['duration_days'],event['tic_id'])
    ss=images(pv.PIX,1/144)
    fig,axs=plt.subplots(2,2,figsize=(10.5,6.6),layout='constrained')
    fig.suptitle('TIC 63082902    /    2MASS J07515777+1807352     •     TESS at the published ephemeris',
                 fontsize=14,weight='bold',color='#19324e')
    pulse=panel(axs[0,0],ss,epoch,duration,'White dwarf in front','#0a6866')
    occult=panel(axs[0,1],ss,ts,2.616/24,'White dwarf behind the primary','#8e4145')
    assert len(pulse)==8 and len(occult)==11
    write_table(dest/'pulse.csv',pulse)
    write_table(dest/'occultation.csv',occult)
    ax=axs[1,0]
    x=np.arange(len(pulse))
    ax.errorbar(x,[r['height']/1000 for r in pulse],[r['error']/1000 for r in pulse],fmt='o',ms=5,lw=1.2,capsize=2,color='#0a6866')
    ax.axhline(0,color='#596779',lw=.8)
    mean=stack(pulse)
    ax.axhspan((mean['height']-mean['error'])/1e3,(mean['height']+mean['error'])/1e3,color='#0a6866',alpha=.14)
    ax.axhline(ppm/1e3,color='#a84739',ls='--',label='Uniform disk with SED radius')
    ax.set_xticks(x,[str(r['sector']) for r in pulse])
    ax.set(xlabel='TESS sector in chronological order',ylabel='Pulse height (ppt)',ylim=(-1.5,5))
    ax.legend(loc='lower left',fontsize=8,frameon=False)
    ax.set_title('Individual foreground conjunctions',loc='left',fontsize=11,weight='bold')
    ax=axs[1,1]
    pair=np.array([difference(r,pv.PIX,duration,.35) for r in pulse])
    wt=np.array([r['error']**-2 for r in pulse])
    both=np.average(pair,axis=0,weights=wt)
    best=locate(both)
    rng=np.random.default_rng(20261219)
    boot=np.array([locate(np.average(pair[ix],axis=0,weights=wt[ix])) for ix in rng.integers(len(pair),size=(500,len(pair)))])
    np.savez_compressed(dest/'sky_stack.npz',per_cycle=pair,bootstrap=boot,mean=both,weights=wt)
    vmax=np.max(abs(both[1]))
    im=ax.imshow(both[1],extent=[-3.05,3.05,-3.05,3.05],origin='lower',vmin=-vmax,vmax=vmax,cmap='RdBu_r')
    ax.plot(0,0,'+',ms=11,color='k')
    ax.plot(*best[:2],'o',ms=7,mfc='none',color='k')
    ax.set(xlim=(3,-3),ylim=(-3,3),xlabel='East (TESS pixels)',ylabel='North (TESS pixels)')
    ax.set_title('Difference image',loc='left',weight='bold',fontsize=11)
    fig.colorbar(im,ax=ax,shrink=.84,label='ppm per pixel')
    for ax in axs.ravel():
        ax.spines[['right','top']].set_visible(False)
    fig.savefig(dest/'candidate.pdf')
    fig.savefig(dest/'candidate.png',dpi=150)
    result=dict(source_id=sid,tic_id=event['tic_id'],literature='https://arxiv.org/html/2601.14378v1',rv_period=p0,
                superior_btjd=ts,foreground_btjd=epoch,duration_hours=24*duration,impact_parameter=b,
                uniform_net_ppm=ppm,uniform_point_ppm=3650.5*1.08*axis_front/.67**2,
                excluded_btjd=excluded['center_btjd'],excluded_object=excluded['object'],
                pulse=mean,secondary=stack(occult),omit46=stack([r for r in pulse if r['sector']!=46]),
                omit46_and_71=stack([r for r in pulse if r['sector'] not in (46,71)]),
                alternative_apertures={a:stack(short_baseline(ss,epoch,duration,ap=a)) for a in ['1.6','2.1']},
                half_window={str(w):stack(short_baseline(ss,epoch,duration,window=w)) for w in (.25,.5,.7)},
                offset_east_north_pix=best[:2].tolist(),bootstrap_p16_p50_p84=np.percentile(boot[:,:2],[16,50,84],axis=0).tolist(),
                scope='Fixed literature ephemeris and approximate widths. Quadratic baseline within 0.35 d on each side. Formal errors only. The amplitude discrepancy requires a physical fit.')
    dump(dest/'diagnostics.json',clean(result))
    print(mean, result['omit46_and_71'],result['offset_east_north_pix'])


if __name__=='__main__':
    run()

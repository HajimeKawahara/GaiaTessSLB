"""Produce event cards for the retained TESS controls, reading queue and case studies.

The page index is keyed by event ID. Reconstruct the archive light curve
fits, verifying them against the earlier per-visit measurements. Each plate
is for visual review. Labels are diagnostics on overlapping observations.
"""
import argparse
from datetime import datetime, timezone
import gzip
import csv
import textwrap

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MaxNLocator
from matplotlib.lines import Line2D
import numpy as np

from scripts.common.pulse_search import fit_pulse, template
from . import OUT, CAT, ROOT, load, sha, dump
from . import rv
from .roster import records, BATCHES, index
from .catalog import write

INK='#152d43'
TEXT='#2c4b61'
FAINT='#718598'
LIGHT='#c3cfdb'
GRID='#dce5ee'
BLUE='#1362a6'
TEAL='#00796e'
ORANGE='#b54c28'
AMBER='#a26808'
ACCENT='#c53a31'
PAPER='#ffffff'
KIND={'periodic':'Periodic BLS','stack':'Orbit stack','single':'Isolated','window':'Orbit window'}
BAND={'reference':BLUE,'review':TEAL,'caution':AMBER,'screen':FAINT}
ROOTS={'primary':OUT, 'supplement':BATCHES['supplement'], 'window':OUT/'windows'}
FONT=dict(fontsize=8.5,color=TEXT)
EXTENSIONS={name:ROOT/f'results/selection6_{name}_20261223' for name in ('edge','faint')}
ROOTS.update(EXTENSIONS)
INPUTS={}


def pin(p):
    k=str(p.relative_to(ROOT))
    if k not in INPUTS:
        INPUTS[k]=sha(p)
    return p


def js(path):
    return load(pin(path))


def fmt(x,pattern='.1f',default='—'):
    return format(float(x),pattern) if x not in ('',None) else default


def event_data(row):
    """Bring together the right visit series even when two clocks share a source ID."""
    base=ROOTS[row['sample']]
    sid,key=row['source_id'],row['event_id']
    if row['kind']=='window':
        data=js(EXTENSIONS.get(row['sample'],OUT)/'windows/targets'/(sid+'.json'))
        detail=data['detail']
        assert data['event']['event_id']==key
    else:
        data=js(base/'screen/targets'/(sid+'.json'))
        detail=next((e for e in data['detail'] if e['key']==key),None)
        if detail is None:
            # Single events promoted at the native cadence do not always
            # have a retained visit series from the earlier screening step.
            from .diagnose import sectors,refit
            event=next(e for e in data['events'] if e['event_id']==key)
            assert event['kind']=='single' and not event['inspect']
            survey=js(base/'targets'/(sid+'.json'))
            series=[]
            for entry,lc in sectors(survey,base):
                m=entry['sector']
                pin(base/'sectors'/f"{sid}_s{m['sector']:04d}.json")
                pin(base/'processed'/(m['label']+'.npz'))
                series.append((m,lc))
            other,_=refit(series,event['center_btjd'],event['duration_days'],event['gaia_period_days'])
            fits=[f for f in other if f['sector']==event['sector'] and f['cycle']==0]
            assert bool(fits)==(event['raw_ppm'] is not None)
            if fits:
                assert np.isclose(fits[0]['amplitude_ppm'],event['raw_ppm'])
            return fits,other
    isolated=row['kind']=='single'
    if isolated:
        fits=[dict(detail['raw'],sector=int(row['sector']))] if detail['raw'] else []
        other=detail['repeats']
    else:
        which='expected' if row['preferred_width']=='pred' else 'measured'
        fits=detail[which]['fits']
        other=fits
    return fits, other


def folded(row,visits):
    base=ROOTS[row['sample']]
    data={}
    curves=[]
    for f in visits:
        s,c,w=f['sector'],f['center_btjd'],f['duration_days']
        assert np.isclose(w,float(row['fit_duration_days']),rtol=1.e-9)
        if s not in data:
            src=js(base/'sectors'/f"{row['source_id']}_s{s:04d}.json")['sector']
            with np.load(pin(base/'processed'/(src['label']+'.npz'))) as z:
                data[s]=z['time'],z['flux'],float(src['search_bin_days'])
        t,y,dt=data[s]
        r=fit_pulse(t,y,c,w,bin_days=dt)
        assert r is not None, (row['event_id'],s,c)
        for k in ('amplitude_ppm','error_ppm'):
            assert np.isclose(r[k],f[k],rtol=1.e-7,atol=1.e-5),(row['event_id'],s,k,r[k],f[k])
        mask=(abs(t-c)<=1.7*w)&np.isfinite(y)
        u=t[mask]-c
        b=np.polynomial.polynomial.polyval(u/r['half_window'],r['baseline'])
        curves.append((u*24.,(y[mask]-b)*1.e6,r['noise_ppm']))
    return curves


def blank(ax,why):
    ax.set_axis_off()
    ax.text(.5,.5,why,va='center',ha='center',transform=ax.transAxes,**FONT)


def guides(ax):
    ax.set_axisbelow(True)
    ax.yaxis.set_major_locator(MaxNLocator(5,min_n_ticks=3))
    ax.xaxis.set_major_locator(MaxNLocator(5,min_n_ticks=3))
    ax.axhline(0,color=FAINT,lw=.65,zorder=1)
    ax.grid(axis='y',lw=.55,color=GRID)


def profile(ax,r,curves,pixels):
    if not curves:
        blank(ax,'No visit met the local baseline cuts')
        return
    w=float(r['fit_duration_days'])*24
    amp=float(r['fit_ppm'])
    x=np.concatenate([z[0] for z in curves])
    y=np.concatenate([z[1] for z in curves])
    clip=max(np.nanpercentile(np.abs(y),98)*1.25,abs(amp)*1.4,1.)
    guides(ax)
    ax.axvspan(-w/2,w/2,color='#e5f4ef',lw=0,zorder=0)
    ax.scatter(x,y,fc='#607f99',ec='none',s=7 if len(curves)==1 else 4,
               alpha=.74 if len(curves)==1 else .32,rasterized=len(x)>350,zorder=2)
    if len(curves)>1:
        weight=np.concatenate([np.full(len(z[0]),1./z[2]**2) for z in curves])
        bins=np.linspace(-1.7*w,1.7*w,32)
        tot=np.histogram(x,bins,weights=weight)[0]
        good=tot>0
        avg=np.histogram(x,bins,weights=y*weight)[0][good]/tot[good]
        centers=np.histogram(x,bins,weights=x*weight)[0][good]/tot[good]
        ax.plot(centers,avg,'o',color=BLUE,ms=3.2,mec=PAPER,mew=.35,zorder=5)
    if pixels and 'aperture' in pixels:
        xx=(pixels['time']-pixels['center'])*24.
        ax.plot(xx,pixels['aperture'],color=ORANGE,lw=.9,alpha=.86,zorder=3)
    for sign in (1,-1):
        xx=sign*np.array([1.7,.5,.5-1.e-8])*w
        ax.plot(xx,template(xx,0,w)*amp,color=TEAL,lw=1.55,zorder=4)
    xx=np.linspace(-.5+1.e-8,.5-1.e-8,125)*w
    ax.plot(xx,template(xx,0,w)*amp,color=TEAL,lw=1.65,zorder=4)
    ax.set(xlim=(-1.7*w,1.7*w),ylim=(-clip,clip),xlabel='Hours from pulse center',ylabel='Flux  (ppm)')
    ax.set_title('Local flux  /  '+('one visit' if len(curves)==1 else f'{len(curves)} visits'),
                 loc='left',color=INK)


def heights(ax,visits,masked_tic=False,title='Individual visits'):
    if not visits:
        blank(ax,'No other testable visits')
        return
    visits=sorted(visits,key=lambda a:a['center_btjd'])
    x,y,err=np.array([[f[k] for f in visits] for k in ('center_btjd','amplitude_ppm','error_ppm')])
    j=np.arange(len(x))
    guides(ax)
    ax.errorbar(j,y,yerr=err,fmt='none',ecolor=FAINT,lw=.83,capsize=1.4)
    ax.scatter(j,y,c=np.where(y>=0,BLUE,ORANGE),s=17,ec=PAPER,lw=.45,zorder=4)
    use=np.ones(len(y),dtype=bool)
    if masked_tic:
        from .opposition import ASTEROID,masked,MASKED_TIC
        epoch=js(ASTEROID)['center_btjd']
        use=np.array([not masked(f,MASKED_TIC,epoch) for f in visits])
        ax.scatter(j[~use],y[~use],s=50,marker='o',ec=ORANGE,facecolors='none',lw=1.2,zorder=5)
    # Match the original (unmasked) folded fit on the left panel.
    if masked_tic and not use.all():
        title='All visits   /   overlap circled'
    mean=np.average(y,weights=err**-2)
    ax.axhline(mean,color=TEAL,lw=1.3,zorder=3)
    use=np.unique(np.rint(np.linspace(0,len(j)-1,min(len(j),6))).astype(int))
    ax.set_xticks(j[use],['S'+str(visits[k]['sector']) for k in use])
    ax.set(xlim=(-.6,len(x)-.4),xlabel='Time order  /  TESS sector',ylabel='Height  (ppm)')
    ax.set_title(title,loc='left',color=INK)


def stamps(fig,rect,pixels,r):
    if not pixels:
        ax=fig.add_axes(rect)
        blank(ax,'No usable difference frame\n'+r.get('image_status',''))
        return
    x,y,w,h=rect
    span=w*.307
    high=span*fig.get_figwidth()/fig.get_figheight()
    cube=np.stack([pixels[k] for k in ('early','delta','late')])
    lim=np.nanmax(abs(cube))
    if not np.isfinite(lim) or lim<1.e-12:
        lim=1.
    for j,z in enumerate(cube):
        ax=fig.add_axes([x+j*w*.348,y+(h-high)*.50,span,high])
        ax.imshow(z,origin='lower',cmap='RdBu_r',vmin=-lim,vmax=lim,interpolation='nearest')
        ax.set_xticks([])
        ax.set_yticks([])
        ax.plot(*pixels['target'],marker='+',mew=1.6,ms=9,c=INK,ls='none')
        ax.set_title(['Early','Pulse','Late'][j],color=INK,fontsize=8.2,fontweight='bold',pad=4)
        for spine in ax.spines.values():
            spine.set_visible(True)
    fig.text(x,y+h+.008,'Difference frames    /    target +',fontsize=9,weight='bold',color=INK)
    fig.text(x+w/2,y+.009,'9 × 9 pixels   ·   red brightens',ha='center',**FONT)
    line=f"Offset {fmt(r.get('offset_pix'),'.2f')} px"
    if r.get('half_motion_pix'):
        line+=f"   ·   half shift {fmt(r['half_motion_pix'],'.2f')} px"
    fig.text(x+w/2,y-.014,line,ha='center',fontsize=7.6,color=TEXT)


def velocity(ax,r):
    base=EXTENSIONS.get(r['sample'],OUT)/'windows' if r['kind']=='window' else ROOTS[r['sample']]
    data=js(base/'velocity/events'/(r['event_id']+'.json'))
    q=data['fit']['valid']
    rv_root=base/'velocity/followup' if r['kind']=='window' else base/'followup'
    folder=rv_root/r['source_id']
    pin(folder/'epoch_rv.csv')
    pin(folder/'epoch_rv.request.json')
    rv.FOLDER=rv_root
    t,y,err,clean=rv.read_velocity(r['source_id'])
    assert len(t)==q['n'] and len(t)>=9
    theta=q['free']['theta']
    p,_,e,omega,tp,gamma=theta
    t0=tp+rv.fore(p,e,omega)
    phase=rv.wrap(t-t0,p)/p
    grid=np.linspace(-.5,.5,301)
    guides(ax)
    ax.axvline(0,lw=.8,ls='--',color=TEAL)
    samples=rv.wrap(np.array(data['fit']['centers'])-t0,p)/p
    for s in samples:
        ax.axvline(s,lw=1.05,color=ORANGE,alpha=.64)
    ax.errorbar(phase,y-gamma,yerr=err,fmt='none',color=FAINT,lw=.75,capsize=1.5)
    ax.scatter(phase,y-gamma,c=np.where(clean,BLUE,AMBER),s=13,ec=PAPER,lw=.4,zorder=3)
    ax.plot(grid,rv.rv(theta,t0+grid*p)-gamma,lw=1.4,c=TEAL)
    ax.set(xlim=(-.5,.5),xlabel='Phase from RV foreground',ylabel='RV − γ  (km/s)')
    ax.set_title(f"Gaia RV   /   Δχ² {fmt(q['delta_chi2'],'.3g')}   ·   n = {len(t)}",loc='left',color=INK)


def strip(fig,x,y,w):
    fig.add_artist(Line2D([x,x+w],[y,y],color=GRID,lw=1,transform=fig.transFigure))


def labels(fig,y,r,caption):
    sid=r['source_id']
    kind=r['kind']
    pri=r['priority']
    period=fmt(r['period_days'],'.5f')
    where='S'+r['previous_selection'] if r.get('previous_selection','0')!='0' else (
        'S1–5' if r['prior']!='0' else 'outside S1–5')
    nss='no NSS solution' if r['no_nss_solution']=='True' else (
        'other NSS' if r['nss_class']=='none' else r['nss_class'])
    tic='TIC '+r['tic_id'] if r['tic_id'] else 'No TIC match'
    fig.text(.049,y,tic,fontsize=14.3,fontweight='bold',color=INK)
    fig.text(.239,y,f"DR4  {sid}    /    G {fmt(r['g_mag'],'.2f')}    /    {where}    /    {nss}",
             fontsize=9.0,color=TEXT)
    fig.text(.954,y,f"{pri.upper()}    ·    {KIND[kind]}",fontsize=9.2,color=BAND[pri],weight='bold',ha='right')
    height=fmt(r.get('fit_ppm'),'.0f')
    if r.get('fit_err') not in (None,''):
        height+=f" ± {fmt(r['fit_err'],'.0f')}"
    sub=(f"P {period} d     BTJD {fmt(r['center_btjd'],'.5f')}     "
         f"Width {float(r['fit_duration_days'])*24:.2f} h{'*' if r['preferred_width']=='pred' else ''}     Score {fmt(r['score'])}     "
         f"Fit {height} ppm")
    if kind!='single':
        sub+=f"     Positive {r['fit_positive']}/{r['fit_cycles']}     S/N without best {fmt(r['fit_other_snr'])}"
    else:
        sub+=f"     S{r['sector']}     Camera >3σ  {r.get('camera_pos') or '—'} / {r.get('camera_n') or '—'}"
    fig.text(.049,y-.030,sub,fontsize=8.4,color=TEXT)
    if caption:
        line=caption
    elif r['tic_id']=='63082902' and r['kind']=='periodic':
        line='The circled S46 visit overlaps asteroid (71543). See opposition.csv for statistics after removing only that window.'
    else:
        flags=r['warnings'].replace('|',', ').replace('_',' ')
        line=('Check '+flags if flags else 'No automatic warning. Check the individual observations and the orbital constraints.')
    lines=textwrap.wrap(line,width=162)
    if len(lines)>2:
        raise ValueError('Shorten figure caption for '+r['event_id'])
    fig.text(.049,y-.365,'\n'.join(lines),fontsize=8.4,linespacing=1.18,va='top',color=TEXT)


def panel(fig,i,row,caption):
    y=.884-i*.434
    bottom=y-.286
    visits,all_visits=event_data(row)
    if row['kind']=='single' and len(visits)==1 and row['fit_ppm'] and not row.get('fit_err'):
        assert np.isclose(visits[0]['amplitude_ppm'],float(row['fit_ppm']),rtol=1.e-7,atol=1.e-5)
        row=dict(row,fit_err=visits[0]['error_ppm'])
    labels(fig,y,row,caption)
    curves=folded(row,visits)
    single=row['kind']=='single'
    pixels={}
    path=EXTENSIONS.get(row['sample'],OUT)/'image_checks/pixels'/(row['event_id']+'.npz')
    if single and row.get('has_image_fit')=='True' and path.exists():
        with np.load(pin(path)) as cube:
            pixels=dict(cube)
        assert abs(pixels['center']-float(row['center_btjd']))<1.e-5
    profile(fig.add_axes([.083,bottom,.295,.182]),row,curves,pixels)
    mid=[.444,bottom,.214,.182]
    end=fig.add_axes([.739,bottom,.214,.182])
    if single:
        stamps(fig,mid,pixels,row)
    else:
        heights(fig.add_axes(mid),visits,row['tic_id']=='63082902')
    if row['rv_outcome']=='measured':
        velocity(end,row)
    elif single and len(all_visits)>1:
        heights(end,all_visits,title='Visits at catalog period')
    else:
        status={'no_epoch_rv_flag':'No epoch RV flag', 'sparse':'Fewer than nine valid RVs',
                'not_selected':'No RV test in this screen'}.get(row['rv_outcome'],row['rv_outcome'])
        text=[status,'',f"Comparison epochs   {row['comparison_epochs']}",
              f"Common brightenings   {row['common_events']}"]
        if single:
            text+=['',f"Same-draw crossings   {row.get('point_compatible') or '—'}",
                   f"With other coverage   {row.get('with_other') or '—'}"]
        else:
            prefix='pred_' if row['preferred_width']=='pred' else ''
            text+=['',f"SAP S/N   {fmt(row.get('fit_sap_snr'))}",
                   f"Joint geometry draws   {row.get(prefix+'geometry_joint') or '—'}",
                   f"Point-scale draws   {row.get(prefix+'point_joint_scale') or '—'}"]
        blank(end,'\n'.join(text))


def page(rows,name,page_num,total,notes):
    fig=plt.figure(figsize=(12,8.55),facecolor=PAPER)
    fig.text(.049,.954,'SELECTION 6     /     OPENORBIT  2.4     +     TESS',fontsize=9.2,weight='bold',color=TEAL)
    fig.text(.954,.954,f'{name}      {page_num:02d} / {total:02d}',ha='right',fontsize=9.5,color=INK)
    strip(fig,.049,.934,.905)
    strip(fig,.049,.479,.905)
    for j,r in enumerate(rows):
        panel(fig,j,r,notes.get(r['event_id'],{}).get('caption',''))
    fig.text(.049,.020,'Gray points show locally detrended flux. Blue bins and green fits use the same visits. * Predicted width.',
             fontsize=7.3,color=TEXT)
    fig.text(.954,.020,'Orange shows a cutout aperture or the pulse phase on the free RV fit.',ha='right',fontsize=7.3,color=TEXT)
    return fig


def choose(src,preview,keys,sample):
    controls=list(records(pin(src/'controls.csv'))) if sample=='main' else []
    priorities=list(records(pin(src/'review.csv')))
    primary={r['event_id']:r for r in priorities}
    notes={}
    annotations=src/'dispositions.csv'
    if annotations.is_file() or not preview:
        notes=index(pin(annotations),key='event_id')
    extra=(set(keys)|set(notes)).difference(primary)
    if extra:
        with gzip.open(pin(src/'events.csv.gz'),'rt') as f:
            for r in csv.DictReader(f):
                if r['event_id'] in extra:
                    primary[r['event_id']]=r
        assert not extra.difference(primary),sorted(extra.difference(primary))
    if keys:
        return [primary[k] for k in keys],notes
    selected={r['event_id']:primary[r['event_id']] for r in controls}
    for key in notes:
        if notes[key].get('atlas')=='1':
            selected[key]=primary[key]
    for r in priorities:
        if r['priority']!='reference':
            selected[r['event_id']]=r
    return list(selected.values()),notes


def run(preview=False,keys=(),sample='main',smoke=False):
    assert not (smoke and preview)
    INPUTS.clear()
    mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8.0,'text.color':INK,
        'axes.labelsize':8.1,'axes.titlesize':9.0,'axes.titleweight':'bold','axes.titlepad':5.3,
        'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':LIGHT,'axes.labelcolor':TEXT,
        'xtick.color':TEXT,'ytick.color':TEXT,'xtick.labelsize':7.6,'ytick.labelsize':7.6,
        'xtick.major.size':2.8,'ytick.major.size':2.8,'axes.formatter.useoffset':False,'pdf.fonttype':42})
    results=EXTENSIONS.get(sample,OUT)
    catalog=CAT if sample=='main' else CAT/sample
    origin=results/'smoke/catalog' if preview else catalog
    dest=results/'preview/cards' if preview else (results/'smoke/atlas' if smoke else catalog)
    dest.mkdir(parents=True,exist_ok=True)
    rows,notes=choose(origin,preview,keys,sample)
    if sample!='main':
        assert all(r['sample']==sample for r in rows)
    title={'main':'Event atlas','faint':'Faint stars','edge':'Boundary cases'}[sample]
    assert len({r['event_id'] for r in rows})==len(rows)
    total=(len(rows)+1)//2
    entries=[]
    with PdfPages(dest/'atlas.pdf',metadata={'Title':'OpenOrbit and TESS | Selection 6 event atlas',
            'CreationDate':datetime(2026,12,23,tzinfo=timezone.utc)}) as pdf:
        for j in range(total):
            group=rows[j*2:j*2+2]
            for n,r in enumerate(group):
                entries.append(dict(page=j+1,position=('top','bottom')[n],event_id=r['event_id'],
                        source_id=r['source_id'],tic_id=r['tic_id'],kind=r['kind'],priority=r['priority'],
                        preferred_width=r['preferred_width'],warnings=r['warnings']))
            fig=page(group,'PREVIEW' if preview else title,j+1,total,notes)
            pdf.savefig(fig,dpi=150)
            if preview:
                fig.savefig(dest/f'page_{j+1:03d}.png',dpi=112)
            plt.close(fig)
            if (j+1)%10==0:
                print('Wrote page',j+1,flush=True)
    write(dest/'atlas.csv',entries)
    dump(dest/'atlas_inputs.json',dict(inputs=INPUTS,pages=total,entries=len(entries),
         stars=len({r['source_id'] for r in rows}),
         outputs={k:sha(dest/k) for k in ['atlas.csv','atlas.pdf']}))
    print('Plotted',len(rows),'events on',total,'pages from',len(INPUTS),'pinned documents.')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--sample',choices=['main','faint','edge'],default='main')
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('keys',nargs='*')
    args=cli.parse_args()
    if args.keys and not args.preview:
        cli.error('Use --preview for subsets')
    run(**vars(args))

"""Check positive pulse contrasts near a detector gap and a deep dip.

The modified baseline masks are chosen *after* inspection. Their purpose
is to expose sensitivity, not to establish significance or optimize the
survey detection function. The asteroid measurement uses the same frozen
orthogonal image estimator as the previous four close approaches.
"""
import argparse

import numpy as np
from scripts.pixels.tic52869343 import contrast, pulse, mad
from scripts.search.selection3_review import clean
from . import ROOT, OUT, CAT, sha, load, dump
from .catalog import write
from .roster import records
from .solo import calibrate, native
from .motion import analyze

GAP = 'tic37533378_s0062_gaia5649640525651590272_compact_t3008.165303_d0.800000'
DIP = '5302862568373150208_window'
TRACK = '373134006_s0032_2179.625804'


def fit(t, y, center, cad, width, half, mask, order=2):
    """Regress a pulse and low-order drift using only the specified times."""
    m, _ = contrast(t, center, cad, width, half)
    if not m:
        return
    dt, f = t[m.sl]-center, y[m.sl]
    keep = (dt < mask[0]) | (dt > mask[1])
    h = pulse(dt, width, cad)
    if np.count_nonzero((np.abs(dt) > width/2) & keep) < max(6, .25/cad):
        return
    poly = np.vander(dt/half, order+1, increasing=True)
    r = h[keep] - poly[keep] @ np.linalg.lstsq(poly[keep], h[keep], rcond=None)[0]
    if r@r < .2:
        return
    a = r / (r@r)
    height = float(a @ f[keep])
    expected = float(np.linalg.norm(a))
    return dict(height=height, norm=expected, keep=int(keep.sum()),
                before=int(((dt < -width/2)&keep).sum()), after=int(((dt > width/2)&keep).sum()))


def combine(rows):
    w = np.array([r['err']**-2 for r in rows])
    z = np.array([r['height'] for r in rows])
    return dict(n=len(rows), positive=int(sum(z>0)), ppm=np.average(z,weights=w), error=w.sum()**-.5)


def context(key):
    gap = key == GAP
    if gap:
        event = load(OUT/'solo'/key/'result.json')
        sid, tic = event['source_id'], event['tic_id']
        anchor = event['images']['fits'][0]
        p = float(load(OUT/'targets'/(sid+'.json'))['match']['period_days'])
        c, w, half = anchor['center_btjd'], .80, 2.
        visits = [anchor]
        mask = [-half, -.41]
    else:
        event = load(OUT/'draw_checks'/key/'prf'/key/'result.json')
        sid, tic = event['source_id'], event['tic_id']
        c,p,w,half = [event[k] for k in ('center','period','width','half')]
        visits = [dict(sector=int(v['sector']),center_btjd=float(v['center_btjd']),
                       prf=float(v['prf']),prf_error=float(v['prf_error']))
                  for v in records(OUT/'draw_checks'/key/'prf'/key/'cycles.csv') if v['used']=='True']
        mask = [-.18,-.056]
        assert len(visits)==event['stack']['prf']['n']
    folder = OUT/'imaging'/sid
    members = sorted(records(folder/'field.csv'),key=lambda x:x['source_id']!=sid)
    assert members[0]['source_id']==sid and sha(folder/'field.csv')==load(folder/'field.json')['sha256']
    cases = dict(initial=[],masked=[],line=[])
    samples = []
    for v in visits:
        f = folder / f"s{v['sector']:04d}.json"
        a = calibrate(f,members,c,p,w)
        if gap:
            a = native(a)
        t, y, tc = a.t, a.lcs['prf'], v['center_btjd']
        g = abs(t-tc)<half
        # Reconstruct the originally used fixed-position signal.
        m, _ = contrast(t,tc,a.cad,w,half)
        assert m and np.isclose(m.w@y[m.sl],v['prf'])
        cases['initial'].append(dict(sector=a.s,height=v['prf'],err=v['prf_error']))
        for name, order in [('masked',2), ('line',1)]:
            alt = fit(t,y,tc,a.cad,w,half,mask,order)
            if not alt:
                raise ValueError(('Cannot measure visit',a.s,tc))
            scatter=[]
            for trial in np.arange(t[0],t[-1],max(.04,w/5)):
                if abs(trial-tc) < half + .5*w:
                    continue
                ref = fit(t,y,trial,a.cad,w,half,mask,order)
                if ref:
                    scatter.append(ref['height']/ref['norm'])
            assert len(scatter)>25
            alt.update(err=mad(np.array(scatter))*alt['norm'],sector=a.s,controls=len(scatter))
            cases[name].append(alt)
        phase = t[g]-tc
        samples.append((phase, y[g]-np.median(y[g][phase>w/2])))
    results = {k:combine(rows) for k,rows in cases.items()}
    output = dict(event_id=key,tic_id=tic,source_id=sid,period_days=p,epoch_btjd=c,width_days=w,
                  half_span=half,mask_from=mask[0],mask_to=mask[1],n=len(visits))
    for k, q in results.items():
        output.update({k+'_'+a:b for a,b in q.items() if a!='n'})
    print(tic,clean(results),flush=True)
    return output, cases, samples



def plot(dest, moving, document, cases):
    from datetime import datetime, timezone

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from scipy.stats import binned_statistic
    ink, blue, red, teal, gray = '#15334a', '#196aa4', '#b24524', '#007666', '#49687b'
    matplotlib.rcParams.update({'font.family':'DejaVu Sans', 'text.color':ink, 'axes.labelcolor':ink,
                         'axes.spines.right':False, 'axes.spines.top':False, 'axes.edgecolor':'#b2c3d3',
                         'xtick.color':ink, 'ytick.color':ink, 'xtick.labelsize':8.5, 'ytick.labelsize':8.5,
                         'pdf.fonttype':42})
    fig = plt.figure(figsize=(10.1,12.7))
    tx=fig.text
    tx(.055,.966,'SELECTION 6    /    TESS FOLLOW-UP',color=teal,weight='bold',fontsize=9)
    tx(.053,.931,'What changes the pulse height?',fontsize=23,weight='bold')
    tx(.055,.906,'Three tests at fixed detection times. The shaded blue intervals mark the original pulse windows.',
       fontsize=10.5)
    def line(h):
        fig.add_artist(Line2D([.055,.947],[h,h],transform=fig.transFigure,color='#abc0cd',lw=.8))
    def annotation(h, values):
        for j,(title, value, color) in enumerate(values):
            tx(.63,h-.022*j,title,color=color,fontsize=9.5)
            tx(.945,h-.022*j,value,ha='right',color=color,fontsize=10.2,weight='bold')
    def axes(y):
        ax=fig.add_axes([.117,y,.467,.117])
        ax.axhline(0,c='#95aabb',lw=.7)
        ax.grid(axis='y',lw=.45,color='#d3dfea')
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
        ax.set_ylabel('Flux (ppm)')
        return ax
    line(.891)
    tx(.055,.867,'TIC 373134006    /    Sector 32',weight='bold',fontsize=14)
    tx(.945,.867,'Asteroid (348750) 2006 HQ41',weight='bold',ha='right',color=red,fontsize=13)
    t = (np.array(document['time'])-moving['detection_btjd'])*24
    ax = axes(.706)
    ax.axvspan(-12*moving['width'],12*moving['width'],color='#dcecf5')
    for key,color in [('target_ppm',blue), ('corrected_ppm',teal)]:
        ax.plot(t,document[key],'.',ms=4.8,c=color,alpha=.86)
    ax.plot(t,document['modeled_ppm'],color=red,lw=1.6)
    ax.set(xlim=(-4.9,4.9),xlabel='Hours from BTJD %.5f'%moving['detection_btjd'])
    tx(.117,.837,'Target photometry',color=blue,fontsize=9.3)
    tx(.283,.837,'Moving light',color=red,fontsize=9.3)
    tx(.408,.837,'After subtraction',color=teal,fontsize=9.3)
    lim=max(np.max(np.abs(b['image'])) for b in document['stamps'])
    for j,stamp in enumerate(document['stamps']):
        im=fig.add_axes([.628+j*.108,.768,.103,.08])
        im.imshow(stamp['image'],origin='lower',cmap='RdBu_r',vmin=-lim*.84,vmax=lim*.84,
                  interpolation='nearest')
        im.plot(*stamp['xy'],'o',mfc='none',mec=ink,mew=1.3,ms=13)
        im.plot(*document['target'],'+',ms=12,mew=3.6,c='white')
        im.plot(*document['target'],'+',ms=11,mew=1.65,c='#184f60')
        im.set(xlim=(-.5,8.5), ylim=(-.5,8.5), xticks=[],yticks=[])
        im.set_xlabel(f"{stamp['hour']:+.1f} h",labelpad=3,fontsize=8.5)
        for s in im.spines.values():
            s.set_visible(False)
    tx(.63,.732,'Circles follow Horizons. Crosses mark the star.',fontsize=9,color=gray)
    annotation(.708, [(title, f"{moving[k+'_ppm']:+,.0f} ± {moving[k+'_error']:,.0f}", color)
                        for k,title,color in [('target','Original (ppm)',blue),('corrected','Corrected (ppm)',teal)]])
    tx(.055,.649, f"At closest approach the predicted track passes within {moving['minimum_pixels']:.2f} pixel of the star. The corrected pulse is consistent with zero.", fontsize=10)
    for i,(q,details,samples) in enumerate(cases):
        gap = q['event_id']==GAP
        h=.628-.264*i
        line(h)
        name='Change of baseline after a gap' if gap else 'Dip before a positive trigger'
        label='Sector 62' if gap else '10 visits at a 26.65546 d period'
        tx(.055,h-.027,f"TIC {q['tic_id']}    /    {label}",weight='bold',fontsize=13.6)
        tx(.945,h-.027,name,weight='bold',ha='right',color=red,fontsize=12.1)
        ax=axes(h-.177)
        width=q['width_days']
        span=2 if gap else .47
        aa=np.arange(-span,span+.00001,.05 if gap else .02)
        phase,flux=np.hstack(samples)
        x=(aa[1:]+aa[:-1])/2
        y=binned_statistic(phase,flux,bins=aa,statistic='mean')[0]
        ax.axvspan(-width/2,width/2,color='#dcecf5')
        ax.axvspan(q['mask_from'],q['mask_to'],color='#fbe5d6')
        ax.plot(x,y,'.-',ms=4.6,color=blue,lw=.8)
        ax.set(xlim=(-span,span),xlabel='Days from BTJD %.5f'%q['epoch_btjd'] if gap else 'Days from the nominal pulse')
        tx(.63,h-.072,'Fixed-position image fit (ppm)',fontsize=10.8,weight='bold')
        annotation(h-.101,[(title,f"{q[k+'_ppm']:+,.0f} ± {q[k+'_error']:,.0f}",color)
               for k,title,color in [('initial','Original',blue),('masked','Masked',teal),('line','Linear + mask',gray)]])
        tx(.63,h-.178,'Orange marks excluded baseline samples.',color=red,fontsize=9.3)
        if gap:
            txt='The 5.2-hour gap ends just before the selected window. Fitting the data after the gap leaves little evidence for a pulse.'
        else:
            txt='The nearby dip pulls down the quadratic baseline. Masking the dip leaves five positive measurements in ten visits.'
        tx(.055,h-.235,txt,fontsize=9.9)
    line(.100)
    tx(.055,.079,'These masks were chosen after inspecting the data. Differences illustrate sensitivity to the local baseline.',fontsize=9.5)
    tx(.055,.059,'Errors use shifted times. Binned flux is for display only. Fits use individual samples. The gap leaves little pre-event coverage.',fontsize=9.1,color=gray)
    tx(.055,.037,'Data from TESS and Gaia DR4  ·  JPL Small-Body Identification and Horizons  ·  OpenOrbit v2.4',fontsize=8.8,color=gray)
    fig.savefig(dest/'additional_checks.pdf',dpi=180,metadata=dict(Title='Selection 6 follow-up',
                CreationDate=datetime(2026,12,23,tzinfo=timezone.utc)))
    if dest != CAT:
        fig.savefig(dest/'additional_checks.png',dpi=92)
    plt.close(fig)


def run(smoke):
    dest = OUT/'smoke/checks' if smoke else CAT
    dest.mkdir(exist_ok=True,parents=True)
    moving = analyze(348750, '2006 HQ41', TRACK, OUT, smoke)
    path = OUT/('smoke/motion' if smoke else 'motion')/'348750.json'
    document = load(path)
    write(dest/'asteroids_additional.csv',clean([moving]))
    cases = [context(k) for k in (DIP,GAP)]
    write(dest/'baseline_checks.csv',clean([x[0] for x in cases]))
    plot(dest,moving,document,cases)
    diagnostics = {r['event_id']:d for r,d,_ in cases}
    dump((dest if smoke else OUT)/'baseline_checks.json', clean(dict(fits=diagnostics, motion=sha(path),
         pdf=sha(dest/'additional_checks.pdf'), primary=sha(dest/'baseline_checks.csv'),
         moving_table=sha(dest/'asteroids_additional.csv'))))


if __name__ == '__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    run(**vars(cli.parse_args()))

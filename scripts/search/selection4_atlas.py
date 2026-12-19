"""Diagnostic plots of the Selection 4 review snapshot. All inputs are local."""
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from scripts.search.selection4_review import BASE, CAT, FOLDS, FRAMES, inputs, read
from scripts.search.selection3_review import write_table


def folds():
    rows=read(BASE/'repeat_metrics.csv')
    with PdfPages(CAT/'folds.pdf') as pdf:
        for start in range(0,len(rows),40):
            fig,axes=plt.subplots(10,4,figsize=(14,14))
            fig.subplots_adjust(.025,.033,.975,.917,wspace=.12,hspace=.55)
            fig.text(.025,.968,'Selection 4    /    TESS light curves folded on the detected period',size=16,weight='bold')
            fig.text(.025,.948,'Phase −0.5 to +0.5  ·  shaded trigger window  ·  120 bin medians before harmonic subtraction  ·  local scale per star  ·  label gives TIC, period and positive fits',size=10)
            fig.text(.974,.966,f'{1+start//40:02}',ha='right',size=13)
            for i,ax in enumerate(axes.flat,start):
                ax.set_axis_off()
                if i>=len(rows):continue
                r=rows[i]
                with np.load(FOLDS/(r['source_id']+'.npz')) as z:
                    x=z['phase']; y=z['flux']
                half=.5*float(r['width_phase'])
                ax.set_xlim(-.5,.5)
                ax.axvspan(-half,half,color='#ffe4bc')
                ax.axhline(0,color='#c6d4da',lw=.7)
                ax.plot(x,y,'.-',ms=1.5,lw=.8,color='#1c5073')
                ax.text(0,1.06,f"{i+1:03}   TIC {r['tic_id']}   {float(r['fold_days']):.3f} d   {r['positive']}/{r['n_fits']}",size=9.5,transform=ax.transAxes)
            pdf.savefig(fig)
            plt.close(fig)


def strip(eid):
    with np.load(FRAMES/(eid+'.npz')) as z:
        frames=z['frames']
        x,y=z['target']
    finite=np.abs(frames[np.isfinite(frames)])
    limit=max(1.e-10,np.percentile(finite,99.7)) if len(finite) else 1.
    gap=np.full((9,1),np.nan)
    image=np.hstack([np.hstack((a,gap)) for a in frames])[:,:-1]
    return np.clip(image/limit,-1,1),x,y


def image_row(ax, eid):
    image,x,y=strip(eid)
    ax.imshow(image,origin='lower',cmap='RdBu_r',vmin=-1,vmax=1,interpolation='nearest',aspect='equal')
    ax.plot(np.arange(9)*10+x,np.full(9,y),'+',color='#112230',ms=3.8,mew=.65)
    ax.set_axis_off()


def contacts():
    # Order only for visual inspection. The automatic track fit is never a decision.
    obs={r['event_id']:r for r in inputs()}
    rows=read(BASE/'stamps.csv')
    rows=[r for r in rows if r['image_status']!='unavailable']
    def order(r):
        k=r['event_id']
        speed=float(r['track_speed'] or 0)
        scatter=float(r['track_scatter'] or 9)
        off=float(r['track_offset'] or 9)
        return (obs[k]['native_pass']!='True',-speed/(.4+scatter+off*.25),k)
    rows.sort(key=order)
    write_table(BASE/'image_order.csv',[dict(index=i+1,event_id=r['event_id'],tic_id=r['tic_id'],sector=r['sector']) for i,r in enumerate(rows)])
    for start in range(0,len(rows),84):
        fig,axes=plt.subplots(28,3,figsize=(15,13.5))
        fig.subplots_adjust(.045,.01,.996,.994,wspace=.18,hspace=.12)
        for i,ax in enumerate(axes.T.flat,start):
            ax.set_axis_off()
            if i>=len(rows):continue
            r=rows[i]
            image_row(ax,r['event_id'])
            ax.text(-.015,.5,str(i+1),ha='right',va='center',transform=ax.transAxes,fontsize=10)
        fig.savefig(BASE/f'images{1+start//84:02}.png',dpi=95)
        plt.close(fig)



def extended_atlas():
    from scripts.search.selection4_review import extended
    rows = [r for r in read(CAT/'singles.csv') if r['origin']=='extended sequence']
    assert len(rows)==6
    fig = plt.figure(figsize=(15,9.6))
    fig.text(.032,.95,'Selection 4    /    Extended image sequences',fontsize=18,weight='bold',color='#162e40')
    fig.text(.032,.916,'19 frames spaced by a quarter of the trigger width  ·  frame 10 at the trigger  ·  red positive  ·  blue negative  ·  + target  ·  pixel (0,0) at lower left',size=11)
    fig.text(.032,.891,'Fixed sky pixels, a linear baseline and the temporal median of each pixel removed  ·  independent stretch per event',size=10)
    for i,r in enumerate(sorted(rows,key=lambda r:r['disposition'])):
        top=.843-i*.138
        frames,x,y=extended(r['event_id'])
        lim=np.percentile(np.abs(frames),99)
        strip=np.hstack([np.column_stack([a,np.full(9,np.nan)]) for a in frames])[:,:-1]
        ax=fig.add_axes([.032,top-.083,.936,.077])
        ax.imshow(strip,origin='lower',cmap='RdBu_r',vmin=-lim,vmax=lim,interpolation='nearest')
        ax.plot(np.arange(19)*10+x,np.full(19,y),'+',color='#112230',ms=4.5,mew=.75)
        ax.set_axis_off()
        label=f"{r['review_id']}     TIC {r['tic_id']}     S{r['sector']}    ·    BTJD {float(r['center_btjd']):.5f}"
        fig.text(.032,top,label,fontsize=11,weight='bold',color='#174766')
        fig.text(.966,top,r['disposition']+'    /    '+r['pattern'],fontsize=11,weight='bold',ha='right',color='#9c452a')
        fig.text(.032,top-.098,r['evidence'].replace(' in extended.pdf',''),size=9.6,color='#233945')
    fig.savefig(CAT/'extended.pdf',dpi=160)
    plt.close(fig)


def single_atlas():
    import textwrap
    from scripts.search.selection4_catalog import PER_PAGE
    from scripts.search.selection4_review import PROCESSED, meta

    rows=read(CAT/'singles.csv')
    samples=[('false_positives','False positives',[r for r in rows if r['disposition']=='FP']),
             ('remaining','Other pulse-like triggers',
              [r for r in rows if r['native_pass']=='True' and r['disposition']!='FP'])]
    for name,title,group in samples:
        with PdfPages(CAT/(name+'.pdf')) as pdf:
            for start in range(0,len(group),PER_PAGE):
                fig=plt.figure(figsize=(13,11))
                fig.text(.032,.961,'Selection 4    /    '+title,fontsize=17,weight='bold',color='#162e40')
                fig.text(.966,.961,f'{1+start//PER_PAGE:02}',ha='right',size=14)
                fig.text(.032,.936,'Prepared flux from −1.5 to +1.5 trigger widths  ·  shaded window  ·  independent vertical scales',fontsize=10)
                fig.text(.032,.917,'Nine residual images in time order from −1.05 to +1.05 widths  ·  red positive  ·  blue negative  ·  + target  ·  pixel (0,0) at lower left',fontsize=10)
                for i,r in enumerate(group[start:start+PER_PAGE]):
                    assert r['atlas']==name+'.pdf'
                    assert int(r['page'])==1+start//PER_PAGE and int(r['slot'])==1+i
                    top=.887-i*.146
                    passed='native pass' if r['native_pass']=='True' else 'broader screen'
                    label=f"{r['review_id']}     TIC {r['tic_id']}     S{r['sector']}    ·    BTJD {float(r['center_btjd']):.5f}    ·    {float(r['duration_days'])*24:.2f} h"
                    fig.text(.032,top,label,fontsize=10,weight='bold',color='#174766')
                    fig.text(.966,top,f"{passed}    /    {r['disposition']}    /    {r['pattern']}",fontsize=10,weight='bold',ha='right',color='#9c452a')
                    ax=fig.add_axes([.032,top-.088,.207,.076])
                    sector=meta(r['gaia_dr4_source_id'],r['sector'])
                    with np.load(PROCESSED/(sector['label']+'.npz')) as z:
                        x=(z['time']-float(r['center_btjd']))/float(r['duration_days'])
                        y=z['flux']
                    take=(abs(x)<=1.5)&np.isfinite(y)
                    assert take.any(),r['review_id']
                    ax.axvspan(-.5,.5,color='#ffe2b6')
                    ax.plot(x[take],y[take],'.',ms=2.1 if take.sum()>100 else 3.8,color='#164964')
                    ax.set_xlim(-1.5,1.5)
                    ax.set_axis_off()
                    image_row(fig.add_axes([.254,top-.087,.712,.080]),r['event_id'])
                    note=textwrap.fill(r['evidence'],width=151)
                    fig.text(.032,top-.097,note,fontsize=8.8,color='#233945',va='top')
                pdf.savefig(fig,dpi=140)
                plt.close(fig)
        print(name,len(group),flush=True)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--contact-sheets',action='store_true')
    CAT.mkdir(exist_ok=True)
    if parser.parse_args().contact_sheets:
        contacts()
    folds()
    extended_atlas()
    single_atlas()

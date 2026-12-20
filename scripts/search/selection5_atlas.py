"""Make the Selection 5 review sheets from the exact event keys in the ledgers."""
import csv
from pathlib import Path

from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT/'results/selection5_review_20261220'
CAT = ROOT/'catalogs/selection5'
INK, BLUE, RED = '#173550', '#196880', '#bc4720'


def table(name):
    with (CAT/name).open() as f:
        return list(csv.DictReader(f))


def atlas():
    singles = table('singles.csv')
    repeats = table('periodic.csv')
    path = CAT/'review.pdf'
    with PdfPages(path,metadata=dict(Title='Selection 5   /   TESS review', CreationDate=None,ModDate=None)) as pdf:
        fig,axes = plt.subplots(4,3,figsize=(11.7,8.3))
        fig.subplots_adjust(top=.88,bottom=.09,left=.073,right=.98,hspace=.65,wspace=.3)
        fig.suptitle('Selection 5     /     Periodic triggers',y=.972,weight='bold',color=INK)
        fig.text(.5,.916,'Survey ephemerides  ·  original photometry including the Sector 46 crossing in TIC 63082902',
                 ha='center',color=INK,fontsize=10)
        for a,r in zip(axes.flat,repeats,strict=True):
            with np.load(WORK/'folds'/(r['source_id']+'.npz')) as z:
                a.plot(z['phase'],z['flux']/1000,'.-',color=BLUE,ms=2.7,lw=.8)
            a.axvline(0,color=RED,lw=.8)
            a.set_title(f"TIC {r['tic_id']}  ·  {float(r['fold_days']):.5f} d  ·  {r['disposition']}",size=9,color=INK)
            a.tick_params(labelsize=8)
            a.spines[['top','right']].set_visible(False)
        fig.supxlabel('Phase from search brightening',size=10,color=INK)
        fig.supylabel('Median flux residual (ppt)',size=10,color=INK)
        pdf.savefig(fig)
        plt.close(fig)
        for j in range(0,len(singles),20):
            fig,axes=plt.subplots(20,1,figsize=(9.5,13))
            fig.subplots_adjust(top=.943,bottom=.021,left=.245,right=.975,hspace=.11)
            fig.text(.03,.97,'Selection 5    /    Single triggers',weight='bold',color=INK,fontsize=13)
            fig.text(.97,.97,f'{j//20+2}  /  {1+(len(singles)+19)//20}',ha='right',color=INK)
            fig.text(.03,.953,'Nine time slices spanning 2.1 search widths  ·  + target  ·  red excess  ·  blue deficit  ·  scale per row',
                     size=9,color=INK)
            for a in axes:
                a.axis('off')
            for a,r in zip(axes,singles[j:j+20]):
                t = f"{r['review_id']}   ·   S{r['sector']}\nTIC {r['tic_id']}\n{r['disposition']}   /   {r['pattern']}"
                if r['image_status']=='invalid_norm':
                    t += '  *'
                    fig.text(.03,.005,'* Aperture normalization failed. The images show unscaled residuals.',size=8,color=RED)
                a.text(-.02,.5,t,transform=a.transAxes,ha='right',va='center',size=8,color=INK)
                src = WORK/'frames'/(r['event_id']+'.npz')
                assert r['image_status'] in ('strict','invalid_norm')
                with np.load(src) as z:
                    x,y=z['target']
                    v=z['frames'].astype(float)
                assert v.shape==(9,9,9)
                limit=max(np.nanpercentile(abs(v),99.2),1e-8)
                strip=np.hstack([np.c_[frame,np.full(9,np.nan)] for frame in v])
                a.imshow(strip,origin='lower',interpolation='nearest',cmap='RdBu_r',
                         vmin=-limit,vmax=limit,aspect='auto')
                a.plot(x+10*np.arange(9),[y]*9,'+',color=INK,ms=5,markeredgewidth=.7)
            pdf.savefig(fig,dpi=160)
            plt.close(fig)
    print(path,len(repeats),len(singles))


if __name__ == '__main__':
    atlas()

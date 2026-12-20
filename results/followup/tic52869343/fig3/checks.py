"""Independent SAP bin check and a compact extraction comparison."""
from beaming import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import sys
from sap import qlp
from from_fold import estimate

def replay(out,pred,packet):
    # Recompute the data fold with direct weighted normal equations and nearest grid centers.
    grid=np.arange(220)/220-.5
    data=[];counts=[];points=[];native=[]
    for b in qlp():
        t=b['time']
        y=b['values']['sap']
        w=b['errors']['sap']**-2
        design=np.c_[np.ones(len(t)),t-t.mean()]
        y=y-design@np.linalg.solve((design.T*w)@design,(design.T*w)@y)
        phase=((t-pred.t0)/pred.period+.5)%1-.5
        idx=np.rint(phase*220).astype(int)%220
        groups=[idx==(k-110)%220 for k in range(220)]
        data.append([np.average(y[ok],weights=w[ok]) if ok.any() else np.nan for ok in groups])
        counts.append([int(ok.any()) for ok in groups])
        points.append([ok.sum() for ok in groups])
        native.append([b['native_count'][ok].sum() for ok in groups])
    with np.load(out/'qlp_series.npz') as series:
        np.testing.assert_allclose(series['sap_ppm']-series['baseline_ppm'],series['detrended_ppm'],atol=1.e-8,rtol=0)
        np.testing.assert_allclose(series['detrended_ppm']-series['beaming_ppm']-series['ellipsoidal_ppm'],series['residual_ppm'],atol=1.e-8,rtol=0)
        assert len(series['btjd'])==np.sum(points)
    fold=np.genfromtxt(out/(STEM+'_full_phase_fold.csv'),delimiter=',',names=True)
    assert len(fold)==220
    saved=np.load(out/'qlp_sectors.npz')
    np.testing.assert_allclose(np.array(data),saved['data'],atol=1.e-7,rtol=0,equal_nan=True)
    diff=data-saved['prediction']
    n=np.sum(counts,axis=0)
    for k,v in dict(phase=grid,data=np.nanmean(data,0),sectors=n,binned_points=np.sum(points,0),native_points=np.sum(native,0),
                    prediction=np.nanmean(saved['prediction'],0),residual=np.nanmean(diff,0),error=np.nanstd(diff,0,ddof=1)/np.sqrt(n)).items():
        np.testing.assert_allclose(fold[k],v,atol=1.e-7,rtol=0)
    assert packet['photometry']['binned_points']==np.sum(points)
    assert packet['photometry']['native_points']==np.sum(native)
    return dict(checked_bins=len(fold),maximum_data_difference_ppm=np.max(abs(fold['data']-np.nanmean(data,0))),
        maximum_residual_difference_ppm=np.max(abs(fold['residual']-np.nanmean(diff,0))),
        retained_native=int(np.sum(native)),retained_binned=int(np.sum(points)),minimum_sectors=int(n.min()))

def diagnostic(out):
    packet=json.loads((out/(STEM+'_full_phase_data.json')).read_text())
    for file,digest in packet['inputs_sha256'].items():assert sha(out/file)==digest
    pred=Prediction(packet['posterior_path'])
    audit=replay(out,pred,packet)
    audit["fit_to_fold"]=estimate(out)
    curves=np.genfromtxt(out/(STEM+'_intrinsic_curve.csv'),delimiter=',',names=True)
    summary=json.loads((out/'prediction.json').read_text())
    qlpdata=json.loads((out/'qlp_tests.json').read_text())
    control=json.loads((out/'aperture_tests.json').read_text())
    matched=json.loads((out/'matched.json').read_text())['tests']
    for r in [*qlpdata.values(),*control.values(),*matched.values()]:
        test=r['null_sign_test']
        assert test['configurations']==2**r['sectors']
        assert np.isclose(test['p_upper'],test['positive']/test['configurations'])
        np.testing.assert_allclose(r['injected_ppm'],[pred.ab,0,pred.ae,0],atol=1.e-6,rtol=0)
    dark,orange,blue,gray='#0f172a','#d97706','#075985','#64748b'
    plt.rcParams.update({'font.size':11,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    fig=plt.figure(figsize=(12.6,5.7),layout='constrained')
    gs=fig.add_gridspec(2,2,width_ratios=(1.13,1),wspace=.04)
    phase=np.linspace(-.5,.5,2001)
    label='Pilot' if pred.mode=='pilot' else 'Joint fit'
    axes=[]
    for i,(source,title) in enumerate([('full_phase','QLP SAP   /   5 sectors'),('aperture','1.6-pixel SAP   /   8 sectors')]):
        ax=fig.add_subplot(gs[i,0])
        axes.append(ax)
        f=np.genfromtxt(out/(STEM+'_'+source+'_fold44.csv'),delimiter=',',names=True)
        ax.set_title(title,loc='left',fontsize=12,weight='bold',color=dark)
        ax.axhline(0,lw=.7,color='#cbd5e1')
        ax.plot(phase,np.interp(phase%1,curves['phase'],curves['prediction']),color=orange,lw=2,label=label+' prediction')
        ax.errorbar(f['phase'],f['data'],yerr=f['error'],marker='o',ls='none',color=dark,ecolor=gray,ms=3.6,elinewidth=.9)
        ax.set(xlim=(-.51,.51),xticks=np.linspace(-.5,.5,5),ylabel='TESS flux (ppm)')
        ax.yaxis.set_major_locator(MaxNLocator(5))
        if i==0:ax.legend(frameon=False,fontsize=9,loc='upper left',bbox_to_anchor=(.62,1.2))
        if i==1:ax.set_xlabel('Orbital phase (primary pulse = 0)')
    lim=max(max(abs(x) for x in ax.get_ylim()) for ax in axes)
    for ax in axes:ax.set_ylim(-lim,lim)
    ax=fig.add_subplot(gs[:,1])
    ax.set_title('Beaming semi-amplitude',loc='left',fontsize=12,weight='bold',color=dark)
    ax.axvline(0,ls='--',lw=.8,color=gray)
    band=summary['beam_intrinsic_ppm']
    ax.axvspan(band['p16'],band['p84'],color=orange,alpha=.21)
    ax.axvline(band['median'],color=orange,lw=1.6)
    groups=[(10,'QLP, full orbit',qlpdata['all_phases']),
        (9,'QLP, masked',qlpdata['without_conjunctions']),(8,'QLP + background',qlpdata['background']),
        (6,'Matched QLP',matched['sap']),(5,'Matched 1.6 px',matched['direct']),(4,'Matched profile',matched['profile']),
        (2,'8 sectors, 1.1 px',control['tight']),(1,'8 sectors, 1.6 px',control['without_conjunctions']),
        (0,'8 sectors, 2.1 px',control['wide']),(-1,'8 sectors, profile',control['profile'])]
    for i,name,r in groups:
        x=r['amplitude_ppm'][0]
        s=r['sector_bootstrap_sd_ppm'][0]
        ax.errorbar(x,i,xerr=s,fmt='o',ms=5,color=blue if i in (9,6,1) else gray,elinewidth=1.4,capsize=2)
    for y in [7,3]:ax.axhline(y,color='#e2e8f0',lw=.85)
    ax.set(yticks=[g[0] for g in groups],yticklabels=[g[1] for g in groups],ylim=(-1.8,10.8),xlabel='Fitted amplitude (ppm)')
    ax.xaxis.set_major_locator(MaxNLocator(6))
    ax.tick_params(axis='y',length=0,pad=8)
    fig.supxlabel('Both folds retain all phases in 44 bins. Fits exclude conjunctions except in the first row. Bars show sector bootstrap SD. Orange marks the fixed prediction.',fontsize=10,color=gray)
    file=out/(STEM+'_checks.pdf')
    fig.savefig(file,dpi=180,metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)
    audit['checks_pdf_sha256']=sha(file)
    save(out/'fold_checks.json',audit)
    print('Checked',audit)
if __name__=='__main__':diagnostic(Path(sys.argv[1]))

"""Difference-image PRFs, motion check, and a 2MASS counterpart to Figure 1."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import minimize
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS

from scripts.common.pulse_search import template
from scripts.pixels.inspect_prf_centroids import windows, difference
from . import SECTORS, WORK, RAW
from .common import (FRONT, BACK, ROCK, DURATION, DATA, offset, events, position, read,
                     save, table, sha, fmt_axes)
from .extract import reference

INJECT = {"primary":1200., "secondary":3500.}
NMOCK = 67


def asteroid():
    """Horizons ICRF astrometry from the spacecraft at FFI midpoints (UTC)."""
    content=read(RAW/"asteroid.json")["result"]
    assert "71543" in content and "TESS (spacecraft)" in content and "Date__(UT)" in content
    rows=[row.split(",") for row in content.split("$$SOE")[1].split("$$EOE")[0].strip().splitlines()]
    dt=[datetime.strptime(r[0].strip(),"%Y-%b-%d %H:%M:%S") for r in rows]
    ep=Time(dt,scale="utc").tdb.jd-2457000
    t=np.load(DATA/"s46.npz")["t"]
    with ZipFile(RAW/"s46.zip") as z,z.open(z.namelist()[0]) as f,fits.open(f) as h:
        d=h[1].data
        local=(d["TIME"]-d["TIMECORR"])[d["QUALITY"]==0]
        assert len(local)==len(t)
        wcs=WCS(h[2].header)
        ok=abs(t-ROCK)<.28
        radec=np.array([r[3:6] for r in rows],float)
        ra,dec,mag=[np.interp(local[ok],ep,a) for a in radec.T]
        assert min(local[ok])>ep[0] and max(local[ok])<ep[-1]
        x,y=wcs.world_to_pixel_values(ra,dec)
        coord=position(Time(2457000+ROCK,format="jd",scale="tdb").jyear)
        x0,y0=wcs.world_to_pixel_values(*coord)
    delta=np.hypot(x-x0,y-y0)
    j=np.argmin(delta)
    c=np.argmin(abs(t[ok]-ROCK))
    return dict(object="(71543) 2000 CM120", center_btjd=ROCK, nearest_cadence_btjd=t[ok][j],
                minimum_pixels=delta[j], center_pixels=delta[c], center_V_mag=mag[c],
                target_xy=[x0,y0],btjd=t[ok],asteroid_x=x,asteroid_y=y)


def analyze_sector(s):
    t,y,err,sky,prf,m,fit,mean=reference(s)
    xy=m["reference_xy"]
    J=m["sky_matrix"]
    cad=m["cadence"]
    src=prf.locate(*xy,(9,9))
    test=xy+[.58,-.37]
    check=fit.fit(3.*prf.locate(*test,(9,9)),xy)
    m.update(noiseless_error_arcsec=np.linalg.norm(J@(check["xy"]-test)))
    assert m["noiseless_error_arcsec"]<.02 and check["success"]
    acceptable=(abs(offset(t,FRONT))>3*DURATION)&(abs(offset(t,BACK))>3*DURATION)&(abs(t-ROCK)>.43)
    eligible=[u for u in t[acceptable][::max(1,round(.04/cad))] if windows(t,u,DURATION,cad)]
    rows=[]
    excluded=[]
    images={}
    for kind,k,c in events(t,.055):
        masks=windows(t,c,DURATION,cad)
        base=dict(sector=s,kind=kind,cycle=k,center=c)
        if masks is None:
            excluded.append(dict(**base,reason="incomplete in-event or adjacent baseline"))
            continue
        if abs(c-ROCK)<.25:
            excluded.append(dict(**base,reason="asteroid 71543"))
            continue
        tag=f"{kind}_{s}_{k}"
        sign=1. if kind=="primary" else -1.
        obs=sign*difference(y,masks)
        fitted=fit.fit(obs,xy)
        pos=J@(fitted["xy"]-xy)
        factor=np.sqrt(sum(q/a.sum() for q,a in zip([1,.25,.25],masks)))
        rng=np.random.default_rng(63082902+s*1000+k+(100000 if kind=="secondary" else 0))
        centers=rng.choice(eligible,NMOCK,replace=False)
        sims=[]
        data=[obs]
        scale=m["reference_flux"]*1e-6
        for u0 in centers:
            win=windows(t,u0,DURATION,cad)
            response=difference(template(t,u0,DURATION),win) if kind=="primary" else 1.
            image=sign*difference(y,win)+src*(INJECT[kind]*scale*response)
            trial=fit.fit(image,xy)
            v=J@(trial["xy"]-xy)
            sims.append([u0,*v,trial["amplitude"]/scale,trial["boundary"],trial["success"]])
            data.append(image)
        sims=np.array(sims)
        rad=np.linalg.norm(sims[:,1:3],axis=1)
        rank=(1+sum(rad>=np.linalg.norm(pos)))/(NMOCK+1)
        rows.append(dict(**base,tag=tag,east=pos[0],north=pos[1],radius=np.linalg.norm(pos),
                         boundary=fitted["boundary"],success=fitted["success"],mock_tail=rank,
                         mock_r95=np.quantile(rad,.95),contrast_ppm=fitted["amplitude"]/scale,
                         n_inside=masks[0].sum(),noise_factor=factor))
        images[tag]=np.array(data)
        images[tag+"_mocks"]=sims
        images[tag+"_model"]=fitted["model"]
    images[f"noise_{s}"]=fit.noise
    print(s,len(rows),len(eligible),len(excluded),flush=True)
    return rows,excluded,m,images


def stack(rows,aux,images):
    """Fit a common incident position and positive contrast to all sector images.

    A per-event plane is projected out before stacking. The real and injected
    stacks use the same per-pixel noise model. No centroid cut is applied.
    """
    from PRF import TESS_PRF
    from scripts.pixels.inspect_prf_centroids import Fitter
    by_sector={}
    for s in SECTORS:
        m=aux[s]
        with ZipFile(RAW/f"s{s}.zip") as z,z.open(z.namelist()[0]) as f,fits.open(f) as h:
            hdr=h[1].header
            xx,yy=m["catalogue_xy"]+3
            psf=TESS_PRF(m["camera"],m["ccd"],s,hdr["1CRV4P"]+xx,hdr["2CRV4P"]+yy,
                         localdatadir=str(RAW/"prf/start_s0004"))
        fitter=Fitter(psf,images[f"noise_{s}"])
        ev=[r for r in rows if r["sector"]==s]
        weight=sum(r["noise_factor"]**-2 for r in ev)
        if weight==0:
            continue
        data=sum(images[r["tag"]]/r["noise_factor"]**2 for r in ev)/weight
        by_sector[s]=(fitter,np.sqrt(weight)*m["reference_flux"]*1e-6,
                      np.sqrt(weight)*data.reshape(NMOCK+1,-1)/fitter.noise)
    def score(point):
        a=np.zeros(NMOCK+1)
        b=0.
        for s,(fitter,amp,obs) in by_sector.items():
            m=aux[s]
            pos=m["reference_xy"]+np.linalg.solve(m["sky_matrix"],point)
            p=fitter.project(amp*fitter.prf.locate(*pos,(9,9)).ravel()/fitter.noise)
            a+=obs@p
            b+=p@p
        return a/b,np.maximum(a,0)**2/b
    def best(i):
        out=minimize(lambda u:-score(u)[1][i],[0.,0.],method="Powell",
                     bounds=[(-15.,15.)]*2,options={"xtol":.003,"ftol":1e-8})
        assert out.success
        return out.x
    xy=np.array([best(i) for i in range(NMOCK+1)])
    heights,power=score([0,0])
    rad=np.linalg.norm(xy,axis=1)
    return dict(offset=xy[0],radius=rad[0],mock_radius68=np.quantile(rad[1:],.68),
                mock_radius95=np.quantile(rad[1:],.95),mock_offsets=xy[1:],
                target_ppm=heights[0],mock_mean_ppm=np.mean(heights[1:]),
                mock_sd_ppm=np.std(heights[1:],ddof=1),target_power=power[0])


def process(folder):
    folder.mkdir(parents=True,exist_ok=True)
    veto=asteroid()
    print({k:v for k,v in veto.items() if k not in ["btjd","asteroid_x","asteroid_y"]},flush=True)
    save(folder/"asteroid.json",veto)
    rows,excluded,aux,images=[],[],{},{}
    with ProcessPoolExecutor(5) as pool:
        for r,x,m,img in pool.map(analyze_sector,SECTORS):
            aux[m["sector"]]=m
            rows.extend(r)
            excluded.extend(x)
            images.update(img)
    rows.sort(key=lambda r:r["center"])
    table(folder/"centroids.csv",rows)
    np.savez_compressed(folder/"differences.npz",**images)
    summary=dict(data=list(aux.values()),excluded=excluded,injection_ppm=INJECT,mock_count=NMOCK,
                 window_days=DURATION)
    for kind in INJECT:
        kept=[r for r in rows if r["kind"]==kind]
        mock=np.array([images[r["tag"]+"_mocks"][:,1:3] for r in kept])
        rmax=max(r["radius"] for r in kept)
        rng=np.random.default_rng(720000+len(kept))
        controls=np.mean([x[rng.integers(NMOCK,size=20000)] for x in mock],axis=0)
        mean=np.mean([[r["east"],r["north"]] for r in kept],axis=0)
        r_mock=np.linalg.norm(mock,axis=2)
        out=dict(n=len(kept),injections=mock.shape[0]*mock.shape[1],max_offset=rmax,
                 boundaries=sum(r["boundary"] for r in kept),failed=sum(not r["success"] for r in kept),
                 mock_failed=sum(np.sum(images[r["tag"]+"_mocks"][:,5]==0) for r in kept),
                 exceedances=np.sum(r_mock>=rmax),mean=mean,
                 mean_tail=np.mean(np.linalg.norm(controls,axis=1)>=np.linalg.norm(mean)),
                 stack=stack(kept,aux,images))
        summary[kind]=out
        print(kind,{k:v for k,v in out.items() if k!="stack"},
              {k:v for k,v in out["stack"].items() if k!="mock_offsets"},flush=True)
    save(folder/"pixels.json",summary)


def field(folder):
    frames=sorted((RAW/"atlas").glob("*.fits.gz"))
    stamps=[]
    for f in frames:
        h=fits.getheader(f)
        assert h["FILTER"]=="j" and sha(f)==read(str(f)+".request.json")["sha256"]
        stamps.append(datetime.strptime(h["UT_DATE"]+" "+h["UT"],"%y%m%d %H:%M:%S.%f"))
    epoch=Time(np.mean(Time(stamps,scale="utc").jd),scale="utc",format="jd")
    origin=SkyCoord(*position(epoch.jyear),unit="deg")
    axis=np.arange(-155,156)
    x,y=np.meshgrid(axis,axis)
    sky=origin.spherical_offsets_by(x*u.arcsec,y*u.arcsec)
    values=[]
    for f in frames:
        image,h=fits.getdata(f,header=True)
        w=WCS(h)
        xx,yy=w.world_to_pixel(sky)
        image=(np.array(image,float)-h["SKYVAL"])*10**(.4*(21.-h["MAGZP"]))
        values.append(map_coordinates(image,[yy,xx],cval=np.nan,order=1))
    valid=np.isfinite(values).sum(axis=0)
    assert valid.min()>0
    data=np.nanmean(values,axis=0)
    target=np.where(np.hypot(x,y)<6,data,-np.inf)
    peak=np.unravel_index(np.argmax(target),data.shape)
    assert np.hypot(x[peak],y[peak])<=2.
    save(folder/"field.json",dict(survey="2MASS J",frames=[read(str(f)+".request.json") for f in frames],
            epoch=epoch.isot,ra=origin.ra.deg,dec=origin.dec.deg,peak_displacement=[x[peak],y[peak]],
            coverage_min=valid.min(),east="right",north="up",scale_arcsec=1.0))
    np.savez_compressed(folder/"field.npz",img=data,coverage=valid,axis=axis)
    return data


def render(folder):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle
    from astropy.visualization import ImageNormalize, AsinhStretch
    from .common import savefig
    from csv import DictReader
    img=field(folder)
    summary=read(folder/"pixels.json")
    with (folder/"centroids.csv").open() as f:
        rows=list(DictReader(f))
    sims=np.load(folder/"differences.npz")
    colors=["#0971ab","#d16618","#299363","#9153a5","#c23857"]
    markers=["o","s","^","D","v"]
    for kind in INJECT:
        fig,axs=plt.subplots(1,3,figsize=(11.7,4.5))
        fig.subplots_adjust(left=.054,right=.99,bottom=.21,top=.86,wspace=.215)
        signs=summary[kind]
        fig.text(.054,.94,"TIC 63082902   /   "+("Foreground brightening" if kind=="primary" else "Secondary eclipse"),
                 fontsize=13,fontweight="bold",color="#132f42")
        fig.text(.99,.94,f"{signs['n']} events     {signs['injections']:,} injections",fontsize=10,
                 ha="right",color="#35536c")
        for i,(ax,title) in enumerate(zip(axs,["2MASS   J   ·   1997 Dec 05","Difference images","Central 70″"])):
            ax.set_title(title,fontsize=11,pad=7,loc="left")
            limit=35 if i==2 else 155
            ax.set(xlim=(-limit,limit),ylim=(-limit,limit),aspect="equal",
                   xlabel="East offset (arcsec)")
            if i==0:
                ax.set_ylabel("North offset (arcsec)")
                norm=ImageNormalize(vmin=-.9,vmax=np.percentile(img,99.91),stretch=AsinhStretch(.016))
                ax.imshow(img,origin="lower",extent=[-155.5,155.5]*2,norm=norm,cmap="gray_r",interpolation="nearest")
                ax.plot([-137,-116],[-135,-135],color="#ba2c30",lw=2.7)
                ax.text(-108,-135,"TESS pixel",color="#99232c",fontsize=9,va="center",
                        bbox=dict(facecolor="white",edgecolor="none",alpha=.8,pad=1))
                ax.scatter(0,0,s=210,edgecolor="#b62b35",facecolor="none",lw=1.1)
            else:
                ax.axhline(0,color="#818e94",lw=.6,zorder=-2)
                ax.axvline(0,color="#818e94",lw=.6,zorder=-2)
                for r in rows:
                    if r["kind"]!=kind:
                        continue
                    j=SECTORS.index(int(r["sector"]))
                    z=sims[r["tag"]+"_mocks"]
                    ax.scatter(z[:,1],z[:,2],marker=markers[j],s=9,alpha=.32,lw=0,c=colors[j])
                    ax.scatter(float(r["east"]),float(r["north"]),s=75,lw=1.6,marker=markers[j],
                               facecolor="none",edgecolor=colors[j],zorder=4)
                ax.scatter(*signs["stack"]["offset"],marker="+",s=150,lw=2,c="#112432",zorder=6)
            if i<2:
                ax.add_patch(Rectangle((-35,-35),70,70,ls="--",lw=1.25,ec="#353b40",fc="none"))
            fmt_axes(ax)
        labels=[Line2D([],[],marker=m,ls="",mfc="none",mec=c,mew=1.5,ms=7,label=f"S{s}")
                for m,c,s in zip(markers,colors,SECTORS)]
        labels+=[Line2D([],[],marker="+",ls="",c="#112432",mew=1.8,ms=10,label="Stack"),
                 Line2D([],[],marker="o",ls="",c="#768a95",alpha=.65,ms=4,label="Injected")]
        fig.legend(handles=labels,loc="lower center",bbox_to_anchor=(.525,.01),ncol=7,frameon=False,fontsize=10)
        savefig(fig,folder,"fig1" if kind=="primary" else "secondary_positions")
        plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=WORK/"pixels")
    p.add_argument("--render-only",action="store_true")
    args=p.parse_args()
    if not args.render_only:
        process(args.out)
    render(args.out)

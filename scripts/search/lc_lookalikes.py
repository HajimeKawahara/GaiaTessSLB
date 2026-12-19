"""Screen individual TESS light curves for easily confused single brightenings."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256

import numpy as np
from scripts.common.pulse_search import template
from scripts.search.selection3_review import write_table
from scripts.search.selection12_single_images import ROOT, read, events as events12
from scripts.search.selection12_single_metrics import series
from scripts.search.selection3_single_images import events as events3

OUT = ROOT / "results/lc_lookalikes_20261212"
CAT = ROOT / "catalogs/lc_lookalikes"


def inputs():
    # Keep only the discovery time, width, cadence and light curve for screening.
    curves = {}
    for stream in (events12(), events3()):
        for r in stream:
            k = r["event_id"]
            assert k not in curves
            curves[k] = (r["label"], float(r["center_btjd"]), float(r["duration_days"]),
                         float(r["search_bin_days"]))
    assert len(curves) == 3447
    return dict(sorted(curves.items(), key=lambda kv: sha256(kv[0].encode()).digest()))


def metrics(label, c, w, dt):
    z = series(label)
    q = np.isfinite(z["flux"])
    t = z["time"][q]-c
    y = z["flux"][q] * 1e6
    span = max(.60, 1.5*w)
    gap = np.diff(t) > max(.07, 3*dt)
    margin = np.min(np.abs(np.r_[t[0], t[-1], t[:-1][gap], t[1:][gap]])) - w/2
    inside = abs(t)<w/2
    left = (t < -.65*w) & (t >= -span)
    right = (t > .65*w) & (t <= span)
    if margin < max(.20, .45*w) or min(left.sum(),right.sum())<7 or inside.sum()<4:
        return None
    sides = left | right
    # Straight line between the two flanks. No quadratic detrending in the screen.
    slope = (np.median(y[right])-np.median(y[left]))/(np.median(t[right])-np.median(t[left]))
    residual = y - slope*t
    residual -= np.median(residual[sides])
    noise = max(1.e-6, 1.4826*np.median(abs(residual[sides])))
    h = template(t,0,w)
    amp = np.dot(h,residual)/np.dot(h,h)
    if not amp>0:
        return None
    half = [residual[inside & (t<0)], residual[inside & (t>=0)]]
    if not min(map(len,half)):
        return None
    signal = residual[inside].clip(min=0.)
    level = np.median(residual[inside])
    profile = (residual[inside] - h[inside]*amp)/amp
    scatter = np.sqrt(np.mean(profile**2))
    shift = abs(np.sum(t[inside]*signal)/signal.sum())/w
    return dict(scatter=scatter, shift=shift, margin_d=margin, bins=int(inside.sum()), amp_ppm=amp, side_noise_ppm=noise,
                contrast=level/noise, weak_half=min(map(np.mean,half))/amp,
                tallest_share=signal.max()/signal.sum(), side_drift=abs(slope)*w/amp,
                trough=np.min(residual[sides])/amp, side_top=np.max(residual[sides])/amp,
                balance=abs(np.mean(half[0])-np.mean(half[1]))/amp)


def passes(m):
    return (m is not None and m["contrast"] >= 1.65 and m["weak_half"] >= .35
            and m["tallest_share"] <= .55 and m["side_drift"] < 1.25
            and m["trough"] >= -1.6 and m["side_top"] <= 1.35 and m["balance"] < .55
            and m["scatter"] < .55 and m["shift"] < .10)


def files_by_event():
    meta = {x["label"]:x["path"] for x in read(ROOT/"results/selection12_single_review_20261212/sectors.csv")}
    files = {r["event_id"]:ROOT/meta[r["label"]] for r in events12()}
    for r in read(ROOT/"results/selection3_search_20261212/vetting/single_review/inputs.csv"):
        files[r["event_id"]] = ROOT/r["lc_path"]
    return files


def source_rows():
    rows = read(ROOT/"catalogs/selection12_singles/review.csv")
    for r in read(ROOT/"catalogs/selection3_singles/review.csv"):
        r.update(selection="3", review_id=f"S3-{int(r['review_id']):04d}")
        rows.append(r)
    return {r["event_id"]:r for r in rows}


def native(r, path):
    from scripts.common.pulse_search import prepare_spoc
    from scripts.search.ffi_remaining import extract_cutout
    # The existing reader places each exposure into its own one-second bin.
    if r["product"] == "TESScut aperture":
        z,_ = extract_cutout(path, float(r["ra_deg"]), float(r["dec_deg"]), bin_days=1/86400)
    else:
        z,_ = prepare_spoc({"path":path}, bin_days=1/86400)
    return {k:z[k] for k in ("time","flux","sap")}


def profile(t, exposure, kind, shift, width):
    """Cadence averages of unit-height reference profiles."""
    from scipy.special import erf
    def integral(x):
        if kind == "pulse":
            u = np.clip(2*x/width,-1.,1.)
            return .5*width*(.4*u+.3*(u*np.sqrt(1-u*u)+np.arcsin(u)))
        if kind == "bell":
            sig = width/2.355
            return sig*np.sqrt(np.pi/2)*erf(x/(np.sqrt(2)*sig))
        # Two-sided exponential with decay four times slower than the rise.
        tau = width/(1.25*np.log(2))
        return np.where(x<=0, .25*tau*np.expm1(np.minimum(x,0)*4/tau),
                        -tau*np.expm1(-np.maximum(x,0)/tau))
    x = t-shift
    return (integral(x+exposure/2)-integral(x-exposure/2))/exposure


def compare(z, c, w):
    """Fit a common linear baseline and three symmetric or asymmetric profiles."""
    from scipy.optimize import minimize
    t = (z["time"]-c)/w
    dt = np.median(np.diff(t))
    use = (abs(t)<max(.26/w,1.30)) & np.isfinite(z["flux"])
    x, y = t[use], z["flux"][use]*1.e6
    b = np.column_stack((np.ones_like(x),x))
    outside = abs(x)>.65
    line = np.linalg.lstsq(b[outside], y[outside],rcond=None)[0]
    sig = np.sqrt(np.mean((y[outside]-b[outside]@line)**2))
    if min(sum(x<-.65),sum(x>.65))<4 or not sig>0:
        return {}
    def fit(kind):
        def measure(p):
            h = profile(x, dt, kind, *p)
            design = np.column_stack((b,h))
            coef = np.linalg.lstsq(design,y,rcond=None)[0]
            res = (y-design@coef)/sig
            return (np.dot(res,res) if coef[-1]>0 else 1e20), coef, res, h
        bounds = [(-.48,.48),(.44,1.65)] if kind=="pulse" else [(-.65,.65),(.075,1.8)]
        seeds = {"pulse":[(0,1.),(-.10,.8),(.10,.8)],"bell":[(0,.8),(0,.35)],
                 "flare":[(-.21,.5),(0,.28)]}
        best = min((minimize(lambda p:measure(p)[0],seed,method="Nelder-Mead",bounds=bounds,
                             options=dict(xatol=2.e-5,fatol=1.e-5)) for seed in seeds[kind]),key=lambda r:r.fun)
        return best.x, measure(best.x)
    (shift, width), (rss, coef, res, h) = fit("pulse")
    alt = {k:fit(k)[1][0] for k in ("bell","flare")}
    hp = h-b@np.linalg.lstsq(b,h,rcond=None)[0]
    snr = coef[-1]*np.linalg.norm(hp)/sig
    core = abs(x-shift) <= width*.6
    sap = z["sap"][use]*1.e6
    sap_amp = np.nan
    if np.all(np.isfinite(sap)):
        sap_amp = float(hp@sap/(hp@hp))
    return dict(native_min=dt*w*1440, fitted_btjd=c+shift*w, fitted_hours=width*w*24,
                samples=int(sum(abs(x-shift)<width/2)), native_ppm=coef[-1], formal_snr=snr,
                native_sap_ppm=sap_amp, side_rms=sig, core_rms_ratio=np.sqrt(np.mean(res[core]**2)),
                alt_gain=rss-min(alt.values()), best_alt=min(alt,key=alt.get),
                shift=shift, scale=width, intercept=coef[0], slope=coef[1])


def close_fit(r):
    ratio = r["native_sap_ppm"]/r["native_ppm"]
    return (r["formal_snr"] >= 7 and r["samples"]>=4 and r["core_rms_ratio"] <= 1.35
            and r["alt_gain"]<=2 and (not np.isfinite(ratio) or .5<=ratio<=2))


def measure(job):
    code, event_id, args, source, path = job
    label,c,w,dt = args
    m = metrics(*args)
    if not passes(m):
        return None
    z = native(source,path)
    use = abs(z["time"]-c)<max(1.,2*w)
    z = {name:v[use] for name,v in z.items()}
    f = compare(z,c,w)
    if f and close_fit(f):
        np.savez_compressed(OUT/f"n{code}.npz",**z)
    return dict(code=code,event_id=event_id,passes=bool(f and close_fit(f)),**f)


def screen():
    OUT.mkdir(parents=True, exist_ok=True)
    paths, original = files_by_event(), source_rows()
    jobs = [(i,k,args,original[k],paths[k]) for i,(k,args) in enumerate(inputs().items(),1)]
    with ProcessPoolExecutor(6) as pool:
        rows = [r for r in pool.map(measure,jobs,chunksize=6) if r is not None]
    write_table(OUT/"screen.csv",rows)
    print(len(rows),"native checks,",sum(r["passes"] for r in rows),"for inspection")


FIRST_PAGE = ["S1-1539","S2-0056","S3-0034","S1-0914","S1-2611"]


def catalog():
    from astropy.table import Table
    from pathlib import Path
    decisions = {r["event_id"]:r for r in read(Path(__file__).with_name("lc_lookalikes_review.csv"))}
    original = source_rows()
    rows = []
    for fit in read(OUT/"screen.csv"):
        if fit["passes"]!="True":
            continue
        key = fit["event_id"]
        v = decisions.pop(key)
        assert fit["code"] == v["code"]
        r = original[key]
        if v["visual"] != "keep" or r["disposition"]!="FP":
            continue
        rid = r["review_id"]
        row = dict(review_id=rid, selection=int(r["selection"]), tic_id=r["tic_id"],
                   gaia_dr4_source_id=r["gaia_dr4_source_id"], sector=int(r["sector"]),
                   camera=int(r["camera"]), ccd=int(r["ccd"]), center_btjd=float(r["center_btjd"]),
                   duration_days=float(r["duration_days"]), product=r["product"], flux_column=r["flux_column"],
                   pattern=r["pattern"], evidence=r["evidence"], disposition="FP",
                   also_matched="S1-2959" if rid=="S1-2958" else "")
        for k in ("native_min fitted_btjd fitted_hours samples native_ppm native_sap_ppm side_rms "
                  "formal_snr core_rms_ratio best_alt alt_gain").split():
            if k=="best_alt":
                row[k] = fit[k]
            elif k=="samples":
                row[k] = int(fit[k])
            else:
                row[k] = round(float(fit[k] or "nan"),8 if k=="fitted_btjd" else 4)
        for k in ("prepared_ppm","aperture_ppm","fixed_sky_ppm"):
            row[k]=float(r[k])
        row.update(controls_pos=int(r["controls_pos"]),controls_n=int(r["controls_n"]),
                   event_id=key,lc_uri=r["lc_uri"],cutout_url=r["cutout_url"])
        rows.append(row)
    assert not decisions
    def order(r):
        rid = r["review_id"]
        return (FIRST_PAGE.index(rid) if rid in FIRST_PAGE else len(FIRST_PAGE),r["pattern"],rid)
    rows.sort(key=order)
    for i,r in enumerate(rows):
        r.update(page=i//5+1,slot=i%5+1)
    CAT.mkdir(exist_ok=True,parents=True)
    write_table(CAT/"false_positives.csv",rows)
    Table(rows=rows).write(CAT/"false_positives.fits",overwrite=True)
    return rows


def figures(rows):
    from scripts.search.selection12_single_figures import (plt, PdfPages, curve, strip, stamp, INK,
                                                          TEAL, BLUE, ORANGE, GRAY, PIX, FRAMES)
    from scripts.search.selection3_single_figures import frames as frames3, PIX as pix3
    original = inputs()
    fits = {r["event_id"]:r for r in read(OUT/"screen.csv")}

    def simultaneous():
        fig, axes = plt.subplots(4, 1, figsize=(10, 10), sharex=True, sharey=True)
        fig.subplots_adjust(left=.09, right=.965, top=.88, bottom=.105, hspace=.16)
        fig.text(.065,.945, "A brightening shared by 31 stars", weight="bold", fontsize=18)
        fig.text(.96,.947, "TESS   /   Sector 105", ha="right", weight="bold", color=TEAL, fontsize=12)
        fig.text(.065,.913, "Blue traces show individual stars. The dark curve is the median in each camera. All panels use the same time origin.", color=GRAY, fontsize=10)
        group = [r for r in rows if r["pattern"]=="COMMON" and r["sector"]==105]
        assert len({r["tic_id"] for r in group}) == len(group) == 31
        for cam, ax in enumerate(axes, 1):
            curves = []
            for r in group:
                if r["camera"] != cam:
                    continue
                z = series(original[r["event_id"]][0])
                t = 24*(z["time"]-4231.42)
                y = z["flux"]*1000
                side = (abs(t)>4) & (abs(t)<12) & np.isfinite(y)
                x = t[abs(t)<6]
                f = y[abs(t)<6]-np.polyval(np.polyfit(t[side], y[side], 1), x)
                ax.plot(x, f, ".-", color=BLUE, alpha=.35, ms=3, lw=.85)
                curves.append((x, f))
            assert np.max(np.ptp(np.array(curves)[:,0],axis=0)) < .05
            ax.axhline(0, color=GRAY, lw=.6, alpha=.5)
            ax.axvline(0, color=ORANGE, lw=1, ls="--")
            ax.plot(*np.median(curves, axis=0), "o-", color=INK, ms=3.5, lw=1.7)
            ax.text(.023,.84,f"Camera {cam}    /    {len(curves)} stars", transform=ax.transAxes,
                    weight="bold", color=TEAL, fontsize=11)
            ax.set(xlim=(-6,6), ylabel="Flux (ppt)", yticks=[-2,0,2,4,6])
            ax.tick_params(labelsize=9)
        axes[-1].set_xlabel("Hours from BTJD 4231.42", fontsize=11)
        fig.text(.09,.031, "Prepared 30-minute bins. A line fitted 4–12 hours from the common reference time was subtracted from each star.", fontsize=9, color=GRAY)
        return fig

    def panel(fig, r, y):
        key = r["event_id"]
        label,c,w,_ = original[key]
        z = series(label)
        a = fits[key]
        with np.load(OUT/f"n{a['code']}.npz") as native_curve:
            t = native_curve["time"]-c
            flux = native_curve["flux"]*1000
            sap = native_curve["sap"]*1000
        with np.load((pix3 if r["selection"]==3 else PIX)/(key+".npz")) as f:
            p = dict(f)
        if r["selection"]==3:
            imgs, _, _ = frames3(r)
            imgs = [img if img is not None else np.full((9,9),np.nan) for img in imgs]
        else:
            with np.load(FRAMES/(r["review_id"]+".npz")) as f:
                imgs = f["frames"]
        fig.text(.037,y+.155,f"{r['review_id']}     TIC {r['tic_id']}     /     S{r['sector']}     /     BTJD {c:.5f}",
                 weight="bold",fontsize=11)
        fig.text(.96,y+.155,f"{r['fitted_hours']:.2f} h    ·    {r['native_ppm']:.0f} ppm      /      {r['pattern']}",
                 ha="right",color=TEAL,weight="bold",fontsize=10.5)
        def ax(x,width):
            return fig.add_axes([x,y+.066,width,.068])
        sector = ax(.061,.17)
        curve(sector,z["time"]-c,z["flux"]*1e3,BLUE,1.75)
        sector.axvline(0,c=ORANGE,lw=.8)
        sector.set_title("Sector   /   days",pad=3)
        limit = max(.26,1.30*w)
        view = abs(t)<limit
        local = ax(.282,.201)
        med = np.nanmedian(flux[view])
        curve(local,t[view]*24,flux[view]-med,BLUE,3.2 if view.sum()<85 else 2.0)
        xx = np.linspace(-limit/w,limit/w,520)
        model = profile(xx,float(a["native_min"])/1440/w,"pulse",float(a["shift"]),float(a["scale"]))
        model = model*float(a["native_ppm"])+float(a["intercept"])+float(a["slope"])*xx
        local.plot(xx*w*24,model/1e3-med,color="#d64b39",lw=1.05)
        local.set_title(f"Native cadence ({r['native_min']:.1f} min)   /   hours",pad=3)
        other = ax(.536,.185)
        if np.isfinite(r["native_sap_ppm"]) and r["flux_column"]!="SAP_FLUX":
            curve(other,t[view]*24,sap[view]-np.nanmedian(sap[view]),ORANGE,3 if view.sum()<85 else 1.95)
            other.set_title("SAP   /   hours",pad=3)
        else:
            near = abs(p["time"]-c)<limit
            curve(other,(p["time"][near]-c)*24,p["aperture"][near]/1e3,TEAL,3)
            other.set_title("Cutout aperture   /   hours",pad=3)
        for a0 in [local,other]:
            a0.set_xlim(-24*limit,24*limit)
        stamp(ax(.745,.10),p,"median_image")
        stamp(ax(.86,.10),p,"delta")
        strip(fig.add_axes([.472,y,.487,.046]),imgs,p["target"])
        why = {"MOVE":"A compact source moves across the stamp.",
               "COMMON":f"{r['controls_pos']} of {r['controls_n']} other stars exceed +3 at this time and width.",
               "REDUCTION":"The excess shrinks or reverses in both cutout fits.",
               "OFF":"The strongest positive pixel lies away from the target.",
               "SKY":"Extended residuals make the aperture sensitive to the sky estimate.",
               "SHIFT":"Strong positive and negative residuals occur in the same aperture."}
        fig.text(.038,y+.025,why[r["pattern"]],fontsize=8.6)
        fig.text(.038,y+.009,f"Cutout fits     {r['aperture_ppm']:+.0f}    /    {r['fixed_sky_ppm']:+.0f} ppm      ·      {r['product']}",color=GRAY)

    with PdfPages(CAT/"atlas.pdf") as pdf:
        for start in range(0,len(rows),5):
            fig = plt.figure(figsize=(12.8,14.25))
            fig.text(.037,.963,"False positives resembling self-lensing pulses",weight="bold",fontsize=16)
            fig.text(.96,.965,f"TESS   /   {start//5+1:02d}",ha="right",weight="bold",fontsize=11,color=TEAL)
            fig.text(.037,.942,"Time from the trigger, flux in parts per thousand. Red curve shows the exposure-averaged pulse fit. Circles mark the target aperture.",color=GRAY,fontsize=9.2)
            for y,r in zip([.757,.574,.391,.208,.025],rows[start:start+5]):
                panel(fig,r,y)
            fig.text(.037,.009,"Nine frames run from early to late across ±1.05 search widths. A cross marks the target. Red indicates excess flux, blue a deficit. Empty frames lack data.",fontsize=8,color=GRAY)
            pdf.savefig(fig,dpi=125)
            if start==0:
                with PdfPages(CAT/"examples.pdf") as samples:
                    samples.savefig(fig,dpi=140)
                    cohort = simultaneous()
                    samples.savefig(cohort,dpi=140)
                    cohort.savefig(OUT/"sector105.png",dpi=92)
                    plt.close(cohort)
                fig.savefig(OUT/"examples.png",dpi=95)
            plt.close(fig)


if __name__ == "__main__":
    import sys
    if "render" not in sys.argv:
        screen()
    rows = catalog()
    print("Selected",len(rows),"distinct events")
    figures(rows)

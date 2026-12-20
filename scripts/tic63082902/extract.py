"""FFI fluxes, timing and local PSFs. Does not read any survey pulse amplitudes."""
import argparse
import re
import subprocess
from zipfile import ZipFile

import numpy as np
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS
from PRF import TESS_PRF

from scripts.pixels.inspect_prf_centroids import Fitter, sky_matrix
from . import SECTORS, RAW, SID, TIC, ROOT
from .common import (DATA, FRONT, BACK, ROCK, clock, offset, position, events,
                     read, sha, save, table, mad)


def cube(s):
    with ZipFile(RAW/f"s{s}.zip") as z, z.open(z.namelist()[0]) as f, fits.open(f) as hdul:
        h, d = hdul[1].header, hdul[1].data
        assert h["SECTOR"] == s and d["FLUX"].shape[1:] == (15,15)
        wcs = WCS(hdul[2].header)
        t = clock(s,d)
        qual = (d["QUALITY"]==0)&np.isfinite(t)
        y,err = (np.array(d[k][:,3:12,3:12],float) for k in ("FLUX","FLUX_ERR"))
        good = qual & (np.isfinite(y)&np.isfinite(err)&(err>0)).all((1,2))
        coord = position(Time(2457000+np.median(t[good]),format="jd",scale="tdb").jyear)
        xy = np.array(wcs.world_to_pixel_values(*coord))
        cam, ccd = h["CAMERA"], h["CCD"]
        refs = read(RAW/f"prf{s}.json")
        assert len(refs)==4 and all(sha(ROOT/r["path"])==r["sha256"] for r in refs)
        prf = TESS_PRF(cam,ccd,s,h["1CRV4P"]+xy[0],h["2CRV4P"]+xy[1],
                       localdatadir=str(RAW/"prf/start_s0004"))
        info = dict(sector=s, camera=cam, ccd=ccd, cadence=h["TIMEDEL"], total=len(t),
                    good=good.sum(), quality_zero=qual.sum(), first=t[good][0], last=t[good][-1],
                    catalogue_xy=xy-3, max_abs_clock_shift_s=np.nanmax(abs(t-d["TIME"]))*86400)
    assert np.all(np.diff(t[good])>0)
    return t, good, y[good], err[good], wcs, prf, info


def reference(s):
    t,good,y,err,wcs,prf,info = cube(s)
    t = t[good]
    xy = info["catalogue_xy"]
    yy,xx = np.indices((9,9))
    blank = np.hypot(xx-xy[0],yy-xy[1])>3.5
    sky = np.median(y[:,blank],axis=1)
    y -= sky[:,None,None]
    clean = (abs(offset(t,FRONT))>.15)&(abs(offset(t,BACK))>.15)&(abs(t-ROCK)>.3)
    avg = np.mean(y[clean],axis=0)
    noise = np.median(err,axis=0)
    fitter = Fitter(prf,noise)
    ref = fitter.fit(avg,xy)
    assert ref["success"] and not ref["boundary"]
    J = sky_matrix(wcs,ref["xy"]+3)
    info.update(reference_xy=ref["xy"],sky_matrix=J,reference_flux=ref["amplitude"],
                reference_offset_arcsec=J@(ref["xy"]-xy))
    return t,y,err,sky,prf,info,fitter,avg


def external(s, info):
    """Align products by cadence, using target times for the five regular sectors."""
    t, good, *rest = cube(s)
    curves = {}
    for pipeline in ["qlp","tess-spoc","tars"]:
        paths = list((RAW/"lightcurves").glob(f"hlsp_{pipeline}_*s{s:04d}*fits"))
        if not paths:
            continue
        h = fits.getheader(paths[0])
        assert str(h.get("TICID",h.get("TIC_ID")))==TIC and h["SECTOR"] == s
        d = fits.getdata(paths[0],1)
        if pipeline == "qlp":
            assert len(d)==len(t) and np.max(abs(d["TIME"]-t))*86400<3.0
            idx, tt = np.flatnonzero(good & (d["QUALITY"]==0)), t
            curves["qlp"]=tt[idx],d["SAP_FLUX"][idx]
            corrected="KSPSAP_FLUX" if "KSPSAP_FLUX" in d.names else "DET_FLUX"
            curves["qlp_det"]=tt[idx],d[corrected][idx]
            qcad = d["CADENCENO"]
        elif pipeline == "tess-spoc":
            _,i,j = np.intersect1d(qcad,d["CADENCENO"],return_indices=True)
            info["spoc_clock_max_s"] = np.nanmax(abs(d["TIME"][j]-t[i]))*86400
            info["spoc_common"] = len(i)
            assert info["spoc_clock_max_s"] < .1 and len(i) == len(t)
            flag = (d["QUALITY"]==0)&np.isfinite(d["TIME"])
            for key in ["PDCSAP_FLUX","SAP_FLUX"]:
                idx = flag&np.isfinite(d[key])&(d[key+"_ERR"]>0)
                curves[key.split("_")[0].lower()] = d["TIME"][idx],d[key][idx]
        else:
            # TARS uses the FFI field-center time. Match nearest neighbors within half a cadence.
            idx = np.searchsorted(t,d["TIME"])
            ix = np.clip(idx,0,len(t)-1)
            im = np.clip(idx-1,0,len(t)-1)
            ix = np.where(abs(t[im]-d["TIME"])<abs(t[ix]-d["TIME"]),im,ix)
            assert len(np.unique(ix))==len(ix) and np.max(abs(t[ix]-d["TIME"]))<info["cadence"]/2
            curves["tars"]=t[ix],d["FLUX"]
    out = {}
    for name,(tt,yy) in curves.items():
        ok = np.isfinite(tt)&np.isfinite(yy)
        out[name+"_time"]=tt[ok].astype(float)
        out[name]=yy[ok].astype(float)/np.median(yy[ok])-1
    return out


def sector(s, folder):
    t,y,err,sky,prf,info,fitter,avg = reference(s)
    cx,cy = info["reference_xy"]
    yy,xx = np.indices((9,9))
    rad = np.hypot(xx-cx,yy-cy)
    source = prf.locate(cx,cy,(9,9))
    # Linear, fixed spatial response. Fit an independent sky plane on each frame.
    design = np.column_stack([source.ravel(),fitter.B])
    sig = np.median(err,axis=0).ravel()
    weights = (np.linalg.pinv(design/sig[:,None])[0]/sig).reshape(9,9)
    assert abs((weights*source).sum()-1)<1e-10
    payload = dict(t=t,sky=sky,weights=weights,reference=avg,source=source)
    empirical = np.where(rad<2.4,np.maximum(avg,0),0)/sig.reshape(9,9)**2
    for name,w in [("prf",weights), ("profile",empirical), ("ap12",rad<=1.2),
                   ("ap16",rad<=1.6), ("ap20",rad<=2.), ("ap25",rad<=2.5)]:
        f = (y*w).sum((1,2))
        norm = np.median(f)
        payload[name] = f/norm-1
        payload[name+"_err"] = np.sqrt(((err*w)**2).sum((1,2)))/norm
        info[name+"_scatter_ppm"] = mad(np.diff(f/norm))*1e6/np.sqrt(2)
        info[name+"_response"] = (w*source).sum()*info["reference_flux"]/norm
    payload.update(external(s,info))
    info["event_coverage"] = [dict(kind=name,cycle=k,btjd=c,core=int((abs(t-c)<.055).sum()),
                                  closest_days=min(abs(t-c))) for name,k,c in events(t)]
    np.savez_compressed(folder/f"s{s}.npz",**payload)
    print(s, info,flush=True)
    return info


def main(folder):
    folder.mkdir(exist_ok=True,parents=True)
    assert str(read(RAW/"mast/tic.json")["data"][0]["GAIA"])==SID
    sectors=sorted(int(r["sector"]) for r in read(RAW/"sectors.json")["results"])
    assert tuple(sectors)==(*SECTORS,1751)
    # Parse Motherway et al. (2026), arXiv:2601.14378v2, Table 1. Keep the published JD precision.
    text = subprocess.check_output(["pdftotext","-layout",str(RAW/"motherway.pdf"),"-"],text=True)
    rows = [dict(instrument=i,jd=float(t),rv=float(v),error=float(e)) for i,t,v,e in
            re.findall(r"^\s*(APOGEE|NEID)\s+(24\d{5}\.\d+)\s+(-?\d+\.\d+)\s+(\d+\.\d+)",text,re.M)]
    assert len(rows)==18 and sum(r["instrument"]=="NEID" for r in rows)==15
    table(folder/"rv_literature.csv",rows)
    save(folder/"sectors.json",[sector(s,folder) for s in sectors])


if __name__=="__main__":
    from pathlib import Path
    p=argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=DATA)
    main(p.parse_args().out)

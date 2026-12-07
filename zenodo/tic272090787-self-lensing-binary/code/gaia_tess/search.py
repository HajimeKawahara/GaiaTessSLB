"""Matched-filter search for flat-topped pulses (self-lensing) and dips (transits/eclipses).

Detrending is *local and conservative*: for every trial epoch t0 and duration D the baseline is a
low-order polynomial fitted ONLY to two flanking windows of width W on either side of the trial
event (total footprint D + 2W >= 3 D), so the in-event points never enter the baseline and a real
pulse is not self-subtracted (a running median/biweight of width 3 D absorbs ~1/3 of a low-S/N
pulse).  Two filters are run:

    p = 1 : linear baseline,    W = max(D, 6 h)      (white-noise S/N retention 0.82-0.87)
    p = 2 : quadratic baseline, W = max(1.5 D, 9 h)  (retention 0.69; immune to curvature, e.g. spots)

Both are linear FIR filters (kernel = +1/n over the box, minus the least-squares prediction
weights on the flanks), evaluated by correlation on a uniform grid.  For every light curve and
duration the filter with the smaller *empirical* noise (1.4826 MAD of the statistic over the light
curve, floored by the white-noise expectation) is used; S/N = S / noise.  Red noise (stellar
variability, residual systematics) therefore lowers the S/N instead of creating detections.
"""
import functools
import numpy as np
import config as cfg

W_MIN_H = {1: 6.0, 2: 9.0}       # minimum flank width [h]
W_FAC = {1: 1.0, 2: 1.5}         # flank width in units of D
MIN_FRAC_IN = 0.70               # minimum coverage of the in-event window
MIN_FRAC_FL = 0.60               # minimum coverage of each flank
SEG_GAP = 0.25                   # days: gaps larger than this split segments
MIN_SEG_D = 1.0                  # days: ignore shorter segments
DECORRELATE = True               # also search the background/centroid-decorrelated SAP flux


# ---------------------------------------------------------------------------
def bin_lc(lc, target_dt=600.0 / 86400.0):
    """Bin to ~10 min cadence (200-s data -> 600 s) using integer cadence numbers."""
    t = lc['time']; cad = lc['cadence']
    cols = {k: lc[k] for k in ('sap', 'det', 'sysrm', 'bkg', 'x', 'y')}
    dt = lc['dt']
    if not np.isfinite(dt) or len(t) < 50:
        return None
    nb = int(round(target_dt / dt))
    if nb <= 1:
        out = dict(time=t.copy(), orbit=lc['orbit'].copy(), dt=dt, **{k: v.copy() for k, v in cols.items()})
        return out
    key = cad // nb
    uk, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    out = dict(time=np.bincount(inv, t) / cnt, dt=dt * nb)
    for k, v in cols.items():
        good = np.isfinite(v)
        c = np.bincount(inv, good.astype(float), minlength=len(uk))
        s = np.bincount(inv, np.where(good, v, 0.0), minlength=len(uk))
        out[k] = np.where(c > 0, s / np.maximum(c, 1), np.nan)
    orb = np.zeros(len(uk), int); orb[inv] = lc['orbit']
    out['orbit'] = orb
    keep = cnt >= max(1, (nb + 1) // 2)
    for k in list(out):
        if isinstance(out[k], np.ndarray):
            out[k] = out[k][keep]
    return out


def despike(f, nsig=6.0):
    """Mask of points to KEEP: removes isolated single-point outliers only."""
    if len(f) < 7:
        return np.ones(len(f), bool)
    pad = np.pad(f, 2, mode='edge')
    med5 = np.median(np.stack([pad[i:i + len(f)] for i in range(5)]), axis=0)
    r = f - med5
    sig = 1.4826 * np.nanmedian(np.abs(r - np.nanmedian(r)))
    sig = max(sig, 1e-9)
    bad = np.abs(r) > nsig * sig
    left = np.roll(r, 1); right = np.roll(r, -1)
    same = ((np.sign(left) == np.sign(r)) & (np.abs(left) > 3 * sig)) | \
           ((np.sign(right) == np.sign(r)) & (np.abs(right) > 3 * sig))
    return ~(bad & ~same)


def prep(lc):
    """Read-out of qlp.read_lc -> cleaned, binned series dict (or None)."""
    b = bin_lc(lc)
    if b is None or len(b['time']) < 100:
        return None
    keep = despike(b['sap'])
    out = {k: (v[keep] if isinstance(v, np.ndarray) else v) for k, v in b.items()}
    out['t'] = out.pop('time'); out['f'] = out.pop('sap')
    return out


def robust_sigma(f):
    d = np.diff(f[np.isfinite(f)])
    if len(d) < 5:
        return np.nan
    return 1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2.0)


def make_segments(t, orbit, dt):
    """Uniform-grid segments split at gaps > SEG_GAP or orbit changes.

    Returns list of dicts: t (grid), idx (grid index of each input point), sl (slice into input)."""
    segs = []
    if len(t) < 20:
        return segs
    brk = np.where((np.diff(t) > SEG_GAP) | (np.diff(orbit) != 0))[0]
    starts = np.r_[0, brk + 1]; ends = np.r_[brk + 1, len(t)]
    for a, b in zip(starts, ends):
        if b - a < 10 or t[b - 1] - t[a] < MIN_SEG_D:
            continue
        ts = t[a:b]
        n = int(round((ts[-1] - ts[0]) / dt)) + 1
        idx = np.clip(np.round((ts - ts[0]) / dt).astype(int), 0, n - 1)
        segs.append(dict(t=ts[0] + dt * np.arange(n), idx=idx, sl=slice(a, b), n=n))
    return segs


def grid_series(seg, y):
    """Values on the segment grid: (filled array, valid mask). Gaps are linearly interpolated."""
    g = np.full(seg['n'], np.nan)
    g[seg['idx']] = y[seg['sl']]
    valid = np.isfinite(g)
    if valid.sum() < 2:
        return np.zeros(seg['n']), valid
    x = np.arange(seg['n'])
    filled = np.interp(x, x[valid], g[valid])
    return filled, valid


@functools.lru_cache(maxsize=None)
def kernel(n, m, p):
    """FIR kernel of length n + 2m: box mean minus order-p polynomial baseline fitted to the flanks."""
    xb = np.arange(n) - (n - 1) / 2.0
    xl = xb[0] - np.arange(m, 0, -1); xr = xb[-1] + np.arange(1, m + 1)
    xf = np.r_[xl, xr]; s = n / 2.0 + m
    X = np.vander(xf / s, p + 1, increasing=True); Xb = np.vander(xb / s, p + 1, increasing=True)
    wf = Xb.mean(0) @ np.linalg.pinv(X)
    k = np.r_[-wf[:m], np.full(n, 1.0 / n), -wf[m:]]
    return k


def nm_for(dur_h, dt, p):
    n = int(round(dur_h / 24.0 / dt))
    n = max(3, n + (1 - n % 2))                         # odd, >= 3
    m = max(int(round(W_FAC[p] * n)), int(round(W_MIN_H[p] / 24.0 / dt)))
    return n, m


def fir_stat(filled, valid, n, m, p):
    """Statistic S on the grid (NaN where the kernel does not fit or coverage is insufficient)."""
    N = len(filled); L = n + 2 * m
    S = np.full(N, np.nan)
    if N < L:
        return S
    k = kernel(n, m, p)
    v = valid.astype(float)
    c = L // 2
    s = np.correlate(filled, k, mode='valid')
    cin = np.correlate(v, np.r_[np.zeros(m), np.ones(n), np.zeros(m)], mode='valid') / n
    cl = np.correlate(v, np.r_[np.ones(m), np.zeros(n + m)], mode='valid') / m
    cr = np.correlate(v, np.r_[np.zeros(n + m), np.ones(m)], mode='valid') / m
    ok = (cin >= MIN_FRAC_IN) & (cl >= MIN_FRAC_FL) & (cr >= MIN_FRAC_FL)
    s[~ok] = np.nan
    S[c:c + len(s)] = s
    return S


def _smooth(y, k=5):
    if len(y) < k:
        return y
    pad = np.pad(y, k // 2, mode='edge')
    return np.median(np.stack([pad[i:i + len(y)] for i in range(k)]), axis=0)


def decorrelate(t, f, orbit, regs, order=3, nclip=4.0):
    """Remove the part of the SAP flux that is linearly explained by the local background and the
    centroid position (the dominant QLP SAP systematics: scattered light, pointing), per segment.

    Model per segment:  f = poly_order(t) + sum_k a_k r_k(t);  only the sum_k a_k r_k term is
    subtracted, so astrophysical signals and slow trends are untouched.  Regressors are
    median-smoothed (5 points) and standardised; the fit is iteratively sigma-clipped so that deep
    eclipses do not drive it.  Returns the corrected flux (same sampling)."""
    out = f.copy()
    if len(t) < 50:
        return out
    brk = np.where((np.diff(t) > SEG_GAP) | (np.diff(orbit) != 0))[0]
    starts = np.r_[0, brk + 1]; ends = np.r_[brk + 1, len(t)]
    for a, b in zip(starts, ends):
        if b - a < 60:
            continue
        ts = t[a:b]; fs = f[a:b]
        tau = (ts - ts.mean()) / max(ts[-1] - ts[0], 1e-6) * 2.0
        cols = [tau ** k for k in range(order + 1)]
        R = []
        for r in regs:
            rs = r[a:b]
            if not np.all(np.isfinite(rs)):
                continue
            rs = _smooth(rs)
            sd = np.std(rs)
            if sd <= 0:
                continue
            R.append((rs - rs.mean()) / sd)
        if not R:
            continue
        X = np.column_stack(cols + R)
        keep = np.ones(len(fs), bool)
        coef = None
        for _ in range(4):
            try:
                coef, *_ = np.linalg.lstsq(X[keep], fs[keep], rcond=None)
            except np.linalg.LinAlgError:
                coef = None; break
            res = fs - X @ coef
            sig = 1.4826 * np.median(np.abs(res[keep] - np.median(res[keep])))
            new_keep = np.abs(res) < nclip * max(sig, 1e-9)
            if new_keep.sum() < 40 or np.array_equal(new_keep, keep):
                keep = new_keep if new_keep.sum() >= 40 else keep
                break
            keep = new_keep
        if coef is None:
            continue
        out[a:b] = fs - X[:, order + 1:] @ coef[order + 1:]
    return out


def stat_maps(t, f, orbit, dt, dur_grid_h=cfg.DUR_GRID_H, f_alt=None):
    """Run both filters for all durations (on f and, if given, on the alternative flux version
    f_alt = decorrelated SAP), keeping per duration the (version, filter) with the lowest noise."""
    """Run both filters for all durations. Returns dict with grid time, S (flux units), z, noise."""
    segs = make_segments(t, orbit, dt)
    if not segs:
        return None
    tt = np.concatenate([s['t'] for s in segs])
    seg_id = np.concatenate([np.full(s['n'], i) for i, s in enumerate(segs)])
    versions = [f] + ([f_alt] if f_alt is not None else [])
    gridsv = [[grid_series(s, fv) for s in segs] for fv in versions]
    grids = gridsv[0]
    sig_w = np.array([robust_sigma(g[0][g[1]]) for g in grids])
    vbest = np.zeros(len(dur_grid_h), int)
    nd = len(dur_grid_h)
    Smap = np.full((nd, len(tt)), np.nan); zmap = np.full((nd, len(tt)), np.nan)
    noise = np.full(nd, np.nan); white = np.full(nd, np.nan); pbest = np.zeros(nd, int); dur_eff = np.zeros(nd)
    for j, D in enumerate(dur_grid_h):
        best = None
        for iv, gv in enumerate(gridsv):
            for p in (1, 2):
                n, m = nm_for(D, dt, p)
                S = np.concatenate([fir_stat(g[0], g[1], n, m, p) for g in gv])
                fin = np.isfinite(S)
                if fin.sum() < 30:
                    continue
                emp = 1.4826 * np.median(np.abs(S[fin] - np.median(S[fin])))
                # white-noise expectation, per point (segments can differ in sigma): use median sigma
                wn = float(np.nanmedian(sig_w)) * np.sqrt(np.sum(kernel(n, m, p) ** 2))
                nz = max(emp, wn)
                if best is None or nz < best[0]:
                    best = (nz, S, p, wn, n * dt * 24.0, iv)
        if best is None:
            continue
        noise[j] = best[0]; Smap[j] = best[1]; pbest[j] = best[2]; white[j] = best[3]; dur_eff[j] = best[4]
        vbest[j] = best[5]
        zmap[j] = best[1] / best[0]
    # the MAD estimate at long durations rests on few independent samples and can be biased low;
    # never let the noise fall faster with duration than white noise would (1/sqrt(D))
    dg = np.array(dur_grid_h, float)
    for j in range(1, nd):
        prev = [noise[k] * np.sqrt(dg[k] / dg[j]) for k in range(j) if np.isfinite(noise[k])]
        if prev and np.isfinite(noise[j]) and max(prev) > noise[j]:
            noise[j] = max(prev)
            zmap[j] = Smap[j] / noise[j]
    return dict(t=tt, seg=seg_id, S=Smap, z=zmap, noise=noise, white=white, p=pbest, dur_eff=dur_eff,
                sig_pt=sig_w, segs=segs, dur_grid=np.array(dur_grid_h, float), ver=vbest, fver=versions)


def extract_events(mp, thresh=5.0, max_events=60):
    """Pick local extrema of |z| above thresh (both signs), best duration per time cluster."""
    events = []
    if mp is None:
        return events
    tt = mp['t']
    for sign in (+1, -1):
        zz = sign * mp['z']
        zz = np.where(np.isfinite(zz), zz, -np.inf)
        best_j = np.argmax(zz, axis=0)
        best = zz[best_j, np.arange(zz.shape[1])].copy()
        used = np.zeros(len(tt), bool)
        nfound = 0
        while nfound < max_events:
            cand = np.where(used, -np.inf, best)
            i = int(np.argmax(cand))
            if not np.isfinite(cand[i]) or cand[i] < thresh:
                break
            j = int(best_j[i]); D = float(mp['dur_grid'][j])
            pj = int(mp['p'][j])
            events.append(dict(t0=float(tt[i]), dur_h=D, dur_eff_h=float(mp['dur_eff'][j]), snr=float(best[i]),
                               sign=sign, amp=float(mp['S'][j, i]), noise=float(mp['noise'][j]),
                               white=float(mp['white'][j]), p=pj, seg=int(mp['seg'][i]),
                               jdur=j, w_h=float(max(W_FAC[pj] * D, W_MIN_H[pj])), sidelobe=0,
                               ver=int(mp['ver'][j])))
            w = (D + 1.5 * max(D, W_MIN_H[1])) / 24.0
            used |= np.abs(tt - tt[i]) < w
            nfound += 1
    return events


def mark_sidelobes(events, ratio=1.3):
    """Flag events whose filter footprint overlaps a stronger event (either sign): the flanks of a
    deep eclipse produce spurious opposite-sign 'events' on either side of it."""
    ev = sorted(events, key=lambda e: -e['snr'])
    for e in ev:
        for s in ev:
            if s is e:
                continue
            near = abs(e['t0'] - s['t0']) < (0.5 * e['dur_h'] + e['w_h'] + 1.0 * s['dur_h']) / 24.0
            stronger = (s['snr'] >= ratio * e['snr']) or (abs(s['amp']) >= 1.5 * abs(e['amp']) and s['snr'] >= 0.5 * e['snr'])
            if near and stronger:
                e['sidelobe'] = 1
                break
    return ev


def local_noise(mp, e, ring_d=3.0):
    """RMS-like scatter (about zero) of the statistic at the event's duration in a ring around the
    event (outside its own footprint, same segment).  Orbit-start ramps and locally enhanced
    variability give a large value even when the light-curve-wide MAD is small."""
    j = e['jdur']
    S = mp['S'][j]; t = mp['t']
    inner = (e['dur_h'] + e['w_h']) / 24.0
    outer = max(ring_d, 3.0 * inner)
    dtm = np.abs(t - e['t0'])
    m = (mp['seg'] == e['seg']) & (dtm > inner) & (dtm < outer) & np.isfinite(S)
    if m.sum() < 20:
        return np.nan
    return float(1.4826 * np.sqrt(np.median(S[m] ** 2)))


def search_prepped(pp, thresh=5.0, f=None):
    f = pp['f'] if f is None else f
    f_alt = decorrelate(pp['t'], f, pp['orbit'], [pp['bkg'], pp['x'], pp['y']]) if DECORRELATE else None
    mp = stat_maps(pp['t'], f, pp['orbit'], pp['dt'], f_alt=f_alt)
    return mark_sidelobes(extract_events(mp, thresh)), mp


def aux_z(pp, key, t0, dur_h, norm=True):
    """z of the p=1 filter applied to an auxiliary series (bkg, x, y, det, sysrm) at (t0, D)."""
    y = np.asarray(pp[key], float)
    ok = np.isfinite(y)
    if ok.sum() < 100:
        return np.nan, np.nan
    if norm:
        sc = np.nanmedian(np.abs(y[ok]))
        y = y / sc if sc > 0 else y
    t = pp['t'][ok]; orb = pp['orbit'][ok]; y = y[ok]
    segs = make_segments(t, orb, pp['dt'])
    n, m = nm_for(dur_h, pp['dt'], 1)
    Sall = []; hit = None
    for s in segs:
        fl, va = grid_series(s, y)
        S = fir_stat(fl, va, n, m, 1)
        Sall.append(S)
        if s['t'][0] <= t0 <= s['t'][-1]:
            hit = S[int(np.argmin(np.abs(s['t'] - t0)))]
    if hit is None or not np.isfinite(hit) or not Sall:
        return np.nan, np.nan
    Sall = np.concatenate(Sall); fin = np.isfinite(Sall)
    if fin.sum() < 30:
        return np.nan, np.nan
    emp = 1.4826 * np.median(np.abs(Sall[fin] - np.median(Sall[fin])))
    return float(hit), float(hit / emp) if emp > 0 else np.nan


def local_fit(t, f, t0, dur_h, order=2, sign=1, refine=True):
    """Polynomial baseline (fit jointly) + box around an event; optional small grid over (t0, D).

    Returns dict(t0, dur_h, amp, amp_err, dchi2, rms, asym, peaked, snr_trim, n_in)."""
    best = None
    Ds = dur_h * (np.array([0.6, 0.75, 0.9, 1.0, 1.15, 1.3, 1.5, 1.8]) if refine else np.array([1.0]))
    for D in Ds:
        half = max(2.0 * D, 12.0) / 24.0
        tcs = t0 + (D / 24.0) * (np.linspace(-0.4, 0.4, 9) if refine else np.array([0.0]))
        for tc in tcs:
            msk = np.abs(t - tc) < half
            if msk.sum() < 12:
                continue
            x = (t[msk] - tc) / half
            box = (np.abs(t[msk] - tc) <= 0.5 * D / 24.0).astype(float)
            if box.sum() < 2 or (1 - box).sum() < 8:
                continue
            X0 = np.vander(x, order + 1, increasing=True)
            X = np.column_stack([X0, box])
            coef, *_ = np.linalg.lstsq(X, f[msk], rcond=None)
            r = f[msk] - X @ coef
            chi = float(np.sum(r * r))
            c0, *_ = np.linalg.lstsq(X0, f[msk], rcond=None)
            chi0 = float(np.sum((f[msk] - X0 @ c0) ** 2))
            if sign * coef[-1] <= 0:
                continue
            if best is None or chi0 - chi > best['_d']:
                dof = max(1, int(msk.sum()) - X.shape[1])
                s2 = chi / dof
                try:
                    cov = s2 * np.linalg.inv(X.T @ X)
                    aerr = float(np.sqrt(cov[-1, -1]))
                except np.linalg.LinAlgError:
                    aerr = np.nan
                rin = (f[msk] - X0 @ coef[:-1])[box > 0]      # in-event flux minus baseline
                tin = t[msk][box > 0] - tc
                amp = float(coef[-1])
                h1 = rin[tin < 0]; h2 = rin[tin >= 0]
                asym = float((h2.mean() - h1.mean()) / amp) if len(h1) and len(h2) else np.nan
                third = np.abs(tin) < D / 24.0 / 6.0
                peaked = float((rin[third].mean() - rin[~third].mean()) / amp) if third.any() and (~third).any() else np.nan
                # significance after removing the two most extreme in-event points (in the event direction)
                if len(rin) >= 5:
                    o = np.argsort(sign * rin)[:-2]
                    snr_trim = float(sign * rin[o].mean() / (np.sqrt(s2) / np.sqrt(len(o))))
                else:
                    snr_trim = np.nan
                # step alternatives (same baseline): a jump at the start or at the end of the box
                tt_ = t[msk] - tc
                chis = []
                for edge in (-0.5 * D / 24.0, 0.5 * D / 24.0):
                    Xs = np.column_stack([X0, (tt_ > edge).astype(float)])
                    cs, *_ = np.linalg.lstsq(Xs, f[msk], rcond=None)
                    chis.append(float(np.sum((f[msk] - Xs @ cs) ** 2)))
                step_dchi = float((chi - min(chis)) / s2)          # > 0: a step fits better than the box
                # largest (3-point median smoothed) deviation outside the box, in units of the amplitude
                rout = r[box == 0]
                if len(rout) >= 5:
                    sm = _smooth(rout, 3)
                    flank_dev = float(np.max(np.abs(sm)) / abs(amp)) if amp != 0 else np.nan
                    flank_sig = float(np.max(np.abs(sm)) / (np.sqrt(s2) / np.sqrt(3.0)))
                else:
                    flank_dev = np.nan; flank_sig = np.nan
                bl = np.vander(np.array([-1.0, 0.0, 1.0]), order + 1, increasing=True) @ coef[:-1]
                slope_r = float(abs(bl[2] - bl[0]) / abs(amp)) if amp != 0 else np.nan
                curv_r = float(abs(bl[1] - 0.5 * (bl[0] + bl[2])) / abs(amp)) if amp != 0 else np.nan
                best = dict(t0=float(tc), dur_h=float(D), amp=amp, amp_err=aerr, dchi2=float((chi0 - chi) / s2),
                            rms=float(np.sqrt(s2)), asym=asym, peaked=peaked, snr_trim=snr_trim,
                            n_in=int(box.sum()), step_dchi=step_dchi, flank_dev=flank_dev, flank_sig=flank_sig,
                            slope_r=slope_r, curv_r=curv_r, _d=chi0 - chi)
    if best:
        best.pop('_d')
    return best

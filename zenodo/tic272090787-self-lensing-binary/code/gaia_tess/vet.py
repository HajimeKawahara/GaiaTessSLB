"""Per-light-curve processing: search + automated vetting metrics (shared by the real search and
the injection-recovery, so that every automated cut is included in the measured efficiency)."""
import numpy as np
import config as cfg, qlp, search as sr, orbits as ob

# ---- automated cuts (applied identically to real and injected events) -------------------------
CUT_BKG = 5.0        # |z| of the same filter applied to the local background series ...
CUT_BKG_RATIO = 8.0  # ... and |d bkg| / (|amp| x F_star(Tmag)) above this (see event_metrics)
CUT_CEN = 5.0        # |z| of the same filter applied to the x / y centroid series ...
CUT_CEN_PIX = 0.7    # ... and |centroid shift| > CUT_CEN_PIX [pixel] x |fractional amplitude|
CUT_CEN_PIX_PULSE = 0.2   # stricter for pulses (self-lensing cannot move the photocentre)
CUT_BKG_ROUGH = 3.0  # point-to-point background scatter inside the event / light-curve-wide
CUT_FLANK_DEV = 1.5  # |deviation| in the flanks (3-pt median) / |amplitude| (and > 5 sigma)
CUT_SLOPE = 8.0      # baseline change across the fit window / |amplitude|
CUT_CURV = 3.0       # baseline curvature term across the fit window / |amplitude|
CUT_TRIM = 3.5       # S/N of the event after removing its two most extreme in-event points
CUT_NEV = 4          # max number of other independent |S/N| >= 6 events (either sign) in the light curve
CUT_NALL = 10        # max number of |S/N| >= 6 events of any kind (short-period EBs, pulsators)
CUT_EDGE_D = 0.5     # event centre at least this many days (+ D/2) from a segment edge
CUT_ASYM = 0.75      # |second-half minus first-half| / amplitude
CUT_PEAK = 0.75      # (central third - outer thirds) / amplitude  (triangular spike ~ 0.67-1)


def load(path):
    lc = qlp.read_lc(path)
    pp = sr.prep(lc)
    if pp is None:
        return None
    pp['tic'] = lc['tic']; pp['sector'] = lc['sector']; pp['camera'] = lc['camera']; pp['ccd'] = lc['ccd']
    pp['tmag'] = lc['tmag']; pp['sap_median'] = lc['sap_median']
    return pp


def event_metrics(pp, e, mp):
    """Add vetting metrics to event dict e (in place)."""
    t0, D = e['t0'], e['dur_h']
    seg = mp['segs'][e['seg']]
    e['d_edge'] = float(min(t0 - seg['t'][0], seg['t'][-1] - t0))
    e['d_bkg'], e['z_bkg'] = sr.aux_z(pp, 'bkg', t0, D, norm=False)
    # background change relative to the flux change, normalised by the stellar flux expected for Tmag.
    # Empirically (first 285 light curves): real deep eclipses have rb < 4.5 (stellar wings leaking into
    # the background estimate), background-driven artefacts have rb ~ 15-400.
    tm = pp.get('tmag')
    fstar = 15000.0 * 10 ** (-0.4 * ((tm if tm is not None and np.isfinite(tm) else 11.0) - 10.0))
    e['rb'] = abs(e['d_bkg']) / (abs(e['amp']) * fstar) if e['amp'] != 0 else np.nan
    for key in ('x', 'y'):
        e['d_' + key], e['z_' + key] = sr.aux_z(pp, key, t0, D, norm=False)    # shift in pixels, z
    a, z = sr.aux_z(pp, 'det', t0, D, norm=False)
    e['amp_det'] = a; e['z_det'] = z
    # local noise and final S/N
    nl = sr.local_noise(mp, e)
    e['noise_loc'] = nl
    e['snr_glob'] = e['snr']
    if np.isfinite(nl) and nl > e['noise']:
        e['snr'] = abs(e['amp']) / nl
    # roughness of the background inside the event window relative to the whole light curve
    bk = pp['bkg']; tt = pp['t']
    inb = np.abs(tt - t0) < 0.6 * D / 24.0
    e['bkg_rough'] = np.nan
    if inb.sum() >= 6 and np.isfinite(bk).sum() > 50:
        d_in = np.diff(bk[inb]); d_all = np.diff(bk[np.isfinite(bk)])
        s_all = 1.4826 * np.median(np.abs(d_all - np.median(d_all)))
        s_in = 1.4826 * np.median(np.abs(d_in - np.median(d_in)))
        if s_all > 0:
            e['bkg_rough'] = float(s_in / s_all)
    fv = mp['fver'][e.get('ver', 0)]
    lf = sr.local_fit(pp['t'], fv, t0, D, order=2, sign=e['sign'])
    if lf:
        e.update({'fit_' + k: v for k, v in lf.items()})
    else:
        e.update({'fit_' + k: np.nan for k in ('t0', 'dur_h', 'amp', 'amp_err', 'dchi2', 'rms', 'asym', 'peaked', 'snr_trim',
                                               'n_in', 'step_dchi', 'flank_dev', 'flank_sig', 'slope_r', 'curv_r')})
    return e


def auto_flags(e, n_big):
    """Return list of failed automated cuts (empty list = pass)."""
    fl = []
    nz = lambda v: v if np.isfinite(v) else 0.0
    if abs(nz(e.get('z_bkg', 0))) > CUT_BKG and nz(e.get('rb', 0)) > CUT_BKG_RATIO:
        fl.append('bkg')
    # centroid: significant shift AND larger than expected for an on-target event with modest blending
    # (on-target: |shift| <~ 0.5 px x |amplitude|; a variable neighbour gives >~ 1 px x |amplitude|)
    amp = abs(nz(e.get('fit_amp', np.nan))) or abs(e['amp'])
    cpix = CUT_CEN_PIX if e['sign'] < 0 else CUT_CEN_PIX_PULSE
    for k in ('x', 'y'):
        if abs(nz(e.get('z_' + k, 0))) > CUT_CEN and abs(nz(e.get('d_' + k, 0))) > cpix * amp:
            fl.append('centroid'); break
    if nz(e.get('bkg_rough', 0)) > CUT_BKG_ROUGH:
        fl.append('bkgrough')
    if nz(e.get('fit_step_dchi', 0)) > 0:
        fl.append('step')
    if nz(e.get('fit_flank_dev', 0)) > CUT_FLANK_DEV and nz(e.get('fit_flank_sig', 0)) > 5.0:
        fl.append('flank')
    if nz(e.get('fit_slope_r', 0)) > CUT_SLOPE or nz(e.get('fit_curv_r', 0)) > CUT_CURV:
        fl.append('ramp')
    if e.get('sidelobe', 0):
        fl.append('sidelobe')
    if np.isfinite(e.get('fit_snr_trim', np.nan)) and e['fit_snr_trim'] < CUT_TRIM:
        fl.append('fewpts')
    if n_big > CUT_NEV or e.get('n_all', 0) > CUT_NALL:
        fl.append('busy')
    if e.get('d_edge', 9) < CUT_EDGE_D + 0.5 * e['dur_h'] / 24.0:
        fl.append('edge')
    if np.isfinite(e.get('fit_asym', np.nan)) and abs(e['fit_asym']) > CUT_ASYM:
        fl.append('asym')
    if np.isfinite(e.get('fit_peaked', np.nan)) and e['fit_peaked'] > CUT_PEAK:
        fl.append('peaked')
    if not np.isfinite(e.get('fit_amp', np.nan)):
        fl.append('nofit')
    return fl


def process(pp, thresh=5.0, inject=None, only_near=None):
    """Search one prepared light curve.

    inject = (t0, dur0_h, amp0, b[, sign]) multiplies the flux by 1 + sign*pulse before searching.
    only_near = (t, tol_d): compute metrics only for events within tol of t (injection speed-up).
    Returns (events, mp)."""
    f = pp['f']
    if inject is not None:
        sgn = inject[4] if len(inject) > 4 else 1.0
        f = f * (1.0 + sgn * ob.ld_pulse(pp['t'], inject[0], inject[1], inject[2], inject[3]))
    q = dict(pp); q['f'] = f
    events, mp = sr.search_prepped(q, thresh)
    n_big = sum(1 for e in events if e['snr'] >= 6.0 and not e['sidelobe'])
    n_all = sum(1 for e in events if e['snr'] >= 6.0)
    out = []
    for e in events:
        if only_near is not None and abs(e['t0'] - only_near[0]) > only_near[1]:
            continue
        event_metrics(q, e, mp)
        if e['snr'] < thresh:
            continue
        e['n_big'] = n_big; e['n_all'] = n_all
        e['flags'] = ','.join(auto_flags(e, n_big - (1 if (e['snr'] >= 6 and not e['sidelobe']) else 0))) or 'ok'
        out.append(e)
    return out, mp

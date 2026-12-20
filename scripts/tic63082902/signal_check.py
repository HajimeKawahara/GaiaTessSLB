"""Forced photometry of both conjunctions with a clock predicted without a pulse.

Hold the shape fixed and allow signed amplitudes. A unit box is averaged over
each exposure. For the physical template the fitted quantity is the mid-event
value at 600 s. Events are combined with their inverse variances. Formal errors
are supplemented by sector deletion and by phase controls on the same frames.
"""

from pathlib import Path
import argparse
import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import cho_factor, cho_solve
from . import WORK, SECTORS
from .common import read, save, table, DATA, mad, ROCK
from .inputs import lightcurves, series, bin10
from .predict import (
    BLUE,
    ORANGE,
    GREY,
    INK,
    TEAL,
    style,
    writefig,
    noise,
    eval_curve,
    fold,
)
from .orbit import centers, elements, EARTH


def ephemeris():
    with np.load(WORK / "no_pulse" / "chains.npz") as z:
        q = np.median(z["q"], axis=(0, 1))
    # The null fit has no information on LD and almost none on the radius.
    # The scale is divided out below. No amplitude constraint from this choice.
    q[13:15] = 0.45, 0.40
    q[25] = 0.75
    return q


def template(q, t, ex, secondary, box=0.0):
    center = centers(elements(q))[int(secondary)]
    if box > 0:
        dt = fold(t, center, q[0]) * q[0]
        return np.clip((0.5 * (box / 24 + ex) - abs(dt)) / ex, 0, 1) * (
            -1.0 if secondary else 1.0
        )
    tm = np.r_[center, t]
    duration = np.r_[1 / 144.0, ex]
    signal = eval_curve(q, tm, duration, q[25] * EARTH, q[23] * 1e-6, secondary)
    return signal[1:] / abs(signal[0])


def solve(q, block, secondary, degree=2, ou=True, box=0.0, shift=0.0):
    t, y, dy, ex, x = block.T
    B = np.vander(x, degree + 1, increasing=True)
    a = template(q, t - shift, ex, secondary, box)
    M = np.column_stack((B, a))
    if ou:
        P = cho_solve(cho_factor(noise(q, t, dy)), M).T
    else:
        P = M.T / dy**2
    cov = np.linalg.inv(P @ M)
    w = cov[-1] @ P
    np.testing.assert_allclose(w @ M, np.r_[np.zeros(degree + 1), 1.0], atol=1e-8)
    return 1.0e6 * (w @ y), 1.0e6 * np.sqrt(cov[-1, -1])


def combine(data, err):
    w = 1 / np.asarray(err) ** 2
    return np.sum(w * data, axis=-1) / np.sum(w, axis=-1), 1 / np.sqrt(
        np.sum(w, axis=-1)
    )


def run(q, name="prf", width=0.55, native=False, degree=2, ou=True, box=0.0, shift=0.0):
    (phot, ix, sec), meta, _ = lightcurves(name, width, native)
    summaries = []
    for secondary in [False, True]:
        data = []
        for n in np.where(sec == secondary)[0]:
            amp, sig = solve(
                q, phot[ix[n] : ix[n + 1]], secondary, degree, ou, box, shift
            )
            data.append(dict(**meta[n], amplitude=amp, error=sig))
        a, s = np.array([[d["amplitude"], d["error"]] for d in data]).T
        sectors = np.array([d["sector"] for d in data])
        amp, sig = combine(a, s)
        leave = [combine(a[sectors != j], s[sectors != j])[0] for j in SECTORS]
        omit = [combine(np.delete(a, j), np.delete(s, j))[0] for j in range(len(s))]
        summaries.append(
            dict(
                extraction=name,
                kind=data[0]["kind"],
                width=width,
                native=native,
                degree=degree,
                OU=ou,
                box_hours=box,
                shift=shift,
                n=len(data),
                positive=np.sum(a > 0),
                amp=amp,
                se=sig,
                z=amp / sig,
                scatter_chi2=np.sum(((a - amp) / s) ** 2),
                jackknife_se=np.std(leave) * np.sqrt(len(leave) - 1),
                minimum_leave_sector=min(leave),
                maximum_leave_sector=max(leave),
                minimum_leave_one=min(omit),
                maximum_leave_one=max(omit),
                leave_sector=leave,
                leave_one=omit,
                events=data,
            )
        )
    return summaries


def controls(q, fid, name, details):
    """Shift the entire predicted pulse comb within the same five sectors.

    Require an observed pulse in the real sample for a control. Do not
    invent data where an event is in a gap. Adjacent phases can overlap.
    """
    groups = {}
    width = 0.55
    for meta in read(DATA / "sectors.json"):
        s = meta["sector"]
        if s not in SECTORS:
            continue
        with np.load(DATA / f"s{s}.npz") as d:
            t, y, dy = series(d, name)
        groups[s] = (t, y, dy, meta["cadence"])
    out = []
    for sh in np.r_[-np.arange(0.85, 4.251, 0.05)[::-1], np.arange(0.85, 4.251, 0.05)]:
        groups_used = []
        for ev in fid["events"]:
            s, k, c = ev["sector"], ev["cycle"], ev["center"]
            t, y, dy, cad = groups[s]
            dt = t - (c + sh)
            ix = abs(dt) < width
            if ix.sum() < 30 or np.any(abs(t[ix] - ROCK) < 0.25):
                continue
            core = dt[abs(dt) < 0.14]
            if len(core) < 0.6 * 0.28 / cad or np.diff(core).max(initial=0) > max(
                0.04, 2.5 * cad
            ):
                continue
            if min(np.sum(ix & (dt < -0.25)), np.sum(ix & (dt > 0.25))) < 10:
                continue
            tt, yy, ee, ex = bin10(t[ix], y[ix], dy[ix], cad)
            cx = np.column_stack((tt, yy, ee, ex, tt - c - sh))
            val, err = solve(q, cx, False, shift=sh)
            groups_used.append([s, k, val, err])
        if len(groups_used) < 5:
            continue
        for idx, (s, k, val, err) in enumerate(groups_used):
            arr = np.array(groups_used)
            leave = combine(*np.delete(arr, idx, axis=0).T[2:])
            details.append(
                dict(
                    extraction=name,
                    shift=sh,
                    sector=s,
                    cycle=k,
                    amp=val,
                    se=err,
                    omit_z=leave[0] / leave[1],
                )
            )
        a, e = combine(*np.array(groups_used).T[2:])
        out.append(
            dict(
                shift_days=sh,
                n=len(groups_used),
                nsector=len(set(r[0] for r in groups_used)),
                amp=a,
                se=e,
                z=a / e,
            )
        )
    z = np.array([x["z"] for x in out])
    return out, dict(
        n=len(z),
        shift_min=min(abs(x["shift_days"]) for x in out),
        n_complete=sum(x["n"] == 8 for x in out),
        median=np.median(z),
        mad=mad(z),
        std=z.std(ddof=1),
        max=float(z.max()),
        min=float(z.min()),
        scaled_se_ppm=fid["se"] * z.std(ddof=1),
        z_scaled=(fid["z"] - np.mean(z)) / z.std(ddof=1),
    )


def display(root, fid, ctrl):
    style()
    fig, (a, r) = plt.subplots(
        1, 2, figsize=(11, 5.5), gridspec_kw={"width_ratios": [1, 1.20], "wspace": 0.34}
    )
    items = fid["events"]
    for j, ev in enumerate(items):
        co = TEAL if ev["sector"] > 46 else BLUE
        a.errorbar(
            ev["amplitude"] / 1e3,
            j,
            ev["error"] * 0,
            ev["error"] / 1e3,
            fmt="o",
            c=co,
            ms=5.2,
            capsize=2,
        )
    a.axvline(0, ls=":", color=GREY)
    a.axvspan(
        (fid["amp"] - fid["se"]) / 1000, (fid["amp"] + fid["se"]) / 1000, fc="#fae1c5"
    )
    a.axvline(fid["amp"] / 1000, lw=1.6, c=ORANGE)
    a.set_yticks(
        range(len(items)), [f"S{e['sector']}     {e['cycle']:+d}" for e in items]
    )
    a.invert_yaxis()
    a.grid(axis="y", color="#e4e8ef")
    a.set_xlabel("Signed peak  [ppt]")
    a.set_title("a    Pulse at the predicted time", loc="left")
    r.axhline(0, c=GREY, lw=0.8)
    r.axhspan(-1, 1, color="#e3f2fa")
    r.scatter(
        [x["shift_days"] for x in ctrl],
        [x["z"] for x in ctrl],
        s=10,
        c=BLUE,
        ec="none",
        label="Controls",
    )
    r.scatter(0, fid["z"], c=ORANGE, s=56, zorder=4)
    r.text(0.21, fid["z"], f"Observed   {fid['z']:.1f}", va="center", c=INK)
    r.set_xlabel("Shift of the event sequence  [days]")
    r.set_ylabel("Signed amplitude / formal error")
    r.set_ylim(-4.5, max(7.5, fid["z"] + 1.0))
    r.set_title("b    Shared phase shifts", loc="left")
    writefig(fig, root, "controls")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=WORK / "signal")
    root = p.parse_args().out
    root.mkdir(exist_ok=True, parents=True)
    q = ephemeris()
    sets = [
        {},
        dict(ou=False),
        dict(box=2.0),
        dict(box=2.0, ou=False),
        dict(box=2.64),
        dict(width=1.0),
        dict(native=True),
        dict(degree=1),
        dict(degree=3),
        dict(width=0.4),
    ]
    sets += [
        dict(name=n)
        for n in (
            "profile",
            "ap12",
            "ap16",
            "ap20",
            "ap25",
            "tars",
            "qlp",
            "qlp_det",
            "pipeline",
            "sap_all",
        )
    ]
    results = [row for cfg in sets for row in run(q, **cfg)]
    fid, sec = results[:2]
    table(
        root / "signals.csv",
        [
            {
                k: v
                for k, v in row.items()
                if k not in ("leave_sector", "leave_one", "events")
            }
            for row in results
        ],
    )
    table(root / "events.csv", fid["events"] + sec["events"])
    detail = []
    ctrl, stats = controls(q, fid, "prf", detail)
    alternate = {}
    for name in ["ap20", "pipeline", "tars"]:
        match = next(o for o in results if o["extraction"] == name)
        _, alternate[name] = controls(q, match, name, detail)
    table(root / "shift_events.csv", detail)
    save(root / "other_shifts.json", alternate)
    table(root / "shifts.csv", ctrl)
    # Show the local likelihood profile separately. No shift optimization in
    # the detection estimate above. Keep the same data at every trial time.
    (phot, ix, secflag), _, _ = lightcurves()
    scan = []
    for m in np.arange(-80, 81, 1):
        a, e = combine(
            *np.array(
                [
                    solve(q, phot[ix[j] : ix[j + 1]], False, shift=m / 1440)
                    for j in np.where(~secflag)[0]
                ]
            ).T
        )
        scan.append(dict(minutes=int(m), amp=a, se=e, z=a / e))
    table(root / "timing.csv", scan)
    k = max(scan, key=lambda z: z["z"])
    near = [z["minutes"] for z in scan if z["z"] > 0 and z["z"] ** 2 > k["z"] ** 2 - 1]
    tm = dict(
        front=centers(elements(q))[0],
        period=q[0],
        best=k,
        interval=[min(near), max(near)],
    )
    print("Signed primary, secondary", fid["amp"], fid["se"], sec["amp"], sec["se"])
    print("All controls", stats, tm)
    save(
        root / "controls.json",
        dict(q=q, timing=tm, shifts=stats, primary=fid, secondary=sec),
    )
    display(root, fid, ctrl)


if __name__ == "__main__":
    main()

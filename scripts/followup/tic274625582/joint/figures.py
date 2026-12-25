"""Replay the SLC panels using saved draws, observation times and exposures."""
import csv
import json

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
from numba import njit, prange
from scipy.linalg import solve
from scripts.tic63082902.orbit import light, state
from .model import DATA, EPOCH, args, orbit, emission, timings, gaia, profile

NAVY = "#182a40"
BLUE = "#1269a2"
TEAL = "#00807f"
ORANGE = "#c46523"
mpl.rcParams.update({"font.size":10, "axes.spines.top":False, "axes.spines.right":False,
                     "axes.edgecolor":"#9daab5", "axes.labelcolor":NAVY, "text.color":NAVY,
                     "xtick.color":NAVY, "ytick.color":NAVY, "pdf.fonttype":42})


def read():
    with (DATA/"parameters.csv").open() as f:
        table = list(csv.DictReader(f))
    return table, json.loads((DATA/"diagnostics.json").read_text())


def conditional(y, covariance, design):
    """Posterior mean of the Gaussian nuisance coefficients."""
    return design.T @ solve(covariance+design@design.T, y, assume_a="pos")


def observations(ref, obs, g, xe, we):
    phot, ix, sec, rv, ast, ax = obs
    o = orbit(ref)
    r, depth, beta = emission(ref, o, g)
    tf, tb = timings(o)
    model = profile(ref, o, r, depth, phot, ix, sec, xe, we)
    events = []
    for j, (lo, hi) in enumerate(zip(ix[:-1], ix[1:])):
        t, y, err, ex, dt = phot[lo:hi].T
        c = tb if sec[j] else tf
        x = t-c-np.rint((t-c)/ref[0])*ref[0]
        noise = np.exp(2*ref[16]-abs(t[:, None]-t)/np.exp(ref[17]))
        noise += np.diag(err**2 + np.exp(2*ref[15]))
        d = .02*np.column_stack((np.ones(len(dt)), dt, dt**2))
        f = model[lo:hi]
        coef = conditional(y-f, noise, (1+f[:, None])*d)
        value = (y-d@coef)/(1+d@coef)
        events.append(np.column_stack((x, value*1e6, (value-f)*1e6, np.full(len(t), sec[j]))))
    pos, vel = np.empty((len(ast), 2)), np.empty(len(rv))
    _, a, b = gaia(ref, o, beta, rv, ast, ax, vel, pos)
    branch = int(b > a)
    ids = np.repeat(np.arange(len(ax)-1), np.diff(ax))
    var = ast[:, 2]**2+np.exp(2*ref[18])
    common = np.exp(2*ref[19])
    cov = np.diag(var)+common*(ids[:, None] == ids)
    y = ast[:, 1]-ast[:, 5]*ref[9]
    d = ast[:, 6:]
    al = y-d@conditional(y-pos[:, branch], cov, d)
    def group(values):
        return np.array([np.average(values[ids == i], weights=1/var[ids == i], axis=0)
                         for i in range(len(ax)-1)])
    err = np.sqrt(common+1/np.bincount(ids, weights=1/var))
    return np.vstack(events), (group(ast[:, 0]), group(al), err, group(al-pos[:, branch]), branch), vel


@njit(cache=True, parallel=True)
def predictions(draws, g, dt, phase, ast, ax, branch):
    out = np.empty((len(draws), 3, len(dt)))
    rvs = np.empty((len(draws), len(phase)))
    al = np.empty((len(draws), len(ax)-1))
    sky = np.empty((len(draws), len(phase), 2))
    for i in prange(len(draws)):
        q = draws[i]
        o = orbit(q)
        r, depth, beta = emission(q, o, g)
        tf, tb = timings(o)
        u1, u2 = 2*np.sqrt(q[11])*q[12], np.sqrt(q[11])*(1-2*q[12])
        dilute = 1/(1+q[13])-depth
        for j in range(len(dt)):
            out[i, 0, j] = 1e6*light(tf+dt[j], 1/144, o, q[7], r, u1, u2, depth, dilute, False)
            out[i, 1, j] = 1e6*light(tf+dt[j], 1/144, o, 0., r, u1, u2, depth, dilute, False)
            out[i, 2, j] = 1e6*light(tb+dt[j], 1/144, o, q[7], r, u1, u2, depth, dilute, True)
        a, B = o[7], o[8]
        co, so, ci = np.cos(q[5]), np.sin(q[5]), o[5]*(1-2*branch)
        for j in range(len(phase)):
            t = tf+q[0]*phase[j]
            s, z = state(t, o, a*B), state(t, o, a*(B-1))
            rvs[i, j] = q[10]+s[4]
            x = q[9]*((1-beta)*s[0]+beta*z[0])
            y = q[9]*ci*((1-beta)*s[1]+beta*z[1])
            sky[i, j, 0] = x*so+y*co
            sky[i, j, 1] = x*co-y*so
        for j in range(len(ax)-1):
            total, wt = 0., 0.
            for k in range(ax[j], ax[j+1]):
                t, _, err, ct, st, pf = ast[k, :6]
                s, z = state(t, o, a*B), state(t, o, a*(B-1))
                x = q[9]*((1-beta)*s[0]+beta*z[0])
                y = q[9]*ci*((1-beta)*s[1]+beta*z[1])
                weight = 1/(err**2+np.exp(2*q[18]))
                total += weight*(x*(ct*co+st*so)+y*(st*co-ct*so))
                wt += weight
            al[i, j] = total/wt
    return out, rvs, al, sky


def band(ax, x, z):
    a, b, c, d, e = np.percentile(z, [2.5, 16, 50, 84, 97.5], axis=0)
    ax.fill_between(x, a, e, color="#d4eef7")
    ax.fill_between(x, b, d, color="#88c7df")
    ax.plot(x, c, color=BLUE, lw=1.8)


def points(ax, x, y, e):
    ax.errorbar(x, y, yerr=e, fmt=".", ms=4, lw=.7, color=NAVY, zorder=3)


def grouped(x, y):
    index = np.rint(72*x)
    return np.array([(j/72, np.mean(y[index == j])) for j in np.unique(index)]).T

def joint():
    with np.load(DATA/"figure_draws.npz") as ar:
        q = ar["reference"]
        draws = ar["q"].reshape(-1, len(q))
    obs, g, xe, we = args()
    events, (t, al, err, residual, sign), velocity = observations(q, obs, g, xe, we)
    dt, phase = np.linspace(-.33, .33, 397), np.linspace(0, 1, 251)
    flux, rv, along, sky = predictions(draws, g, dt, phase, *obs[4:], sign)
    fig, axes = plt.subplots(2, 4, figsize=(14, 5.9), sharex="col",
                             gridspec_kw={"height_ratios":[2.15, 1]})
    fig.subplots_adjust(left=.062, right=.99, wspace=.38, hspace=.105, top=.905, bottom=.11)
    titles = ["Primary pulse", "Secondary eclipse", "Gaia along scan", "Gaia radial velocity"]
    for j, (a, d) in enumerate(axes.T):
        a.set_title(titles[j], loc="left", color=NAVY, weight="bold", pad=10)
        d.axhline(0, color=TEAL, lw=.8)
        for ax in (a, d):
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5 if ax == a else 4))
            ax.tick_params(labelsize=9)
        if j < 2:
            x, y, z, _ = events[events[:, 3] == j].T
            for ax, data in [(a, y), (d, z)]:
                ax.scatter(x, data, color="#c7d3df", s=3, lw=0, alpha=.68, zorder=0)
                bx, by = grouped(x, data)
                ax.scatter(bx, by, color=NAVY, s=9, lw=0, zorder=4)
                ax.set_xlim(dt[0], dt[-1])
            a.axhline(0, lw=.7, color="#8199ad")
            band(a, dt, flux[:, 0 if j == 0 else 2])
            if j == 0:
                a.plot(dt, np.median(flux[:, 0]-flux[:, 1], axis=0), "--", color=ORANGE, lw=1.15, label="Lensing")
                a.plot(dt, np.median(flux[:, 1], axis=0), ":", color="#b32f55", lw=1.5, label="WD transit")
                a.legend(loc="upper left", frameon=False, fontsize=9, ncol=2, handlelength=1.4, columnspacing=1.)
            a.set_ylabel("TESS flux (ppm)")
            d.set_ylabel("Residual (ppm)")
            d.set_xlabel("Days from conjunction")
            a.set_ylim(-1050, 1320)
            d.set_ylim(-950, 950)
        elif j == 2:
            points(a, t, al, err)
            a.scatter(t, np.median(along, axis=0), s=16, edgecolor=BLUE, lw=.9, facecolor="none", zorder=4)
            a.set_ylim(-.81, 1.35)
            a.set_ylabel("Orbital signal (mas)")
            points(d, t, residual, err)
            d.set_ylabel("Residual (mas)")
            d.set_xlabel("BTJD (TDB)")
            inset = a.inset_axes([.12,.742,.76,.248])
            for xy in sky[::20]:
                inset.plot(xy[:, 0], xy[:, 1], color="#a7cce0", alpha=.45, lw=.6)
            xy = np.median(sky, axis=0)
            inset.plot(xy[:, 0], xy[:, 1], color=BLUE, lw=1.15)
            inset.set(xlim=(.54,-.54), ylim=(-.53,.53))
            inset.set_aspect("equal")
            inset.tick_params(labelsize=7, length=2, pad=1)
            inset.set_xticks([.4, 0, -.4])
            inset.set_yticks([-.4, 0, .4])
            inset.set_ylabel("North (mas)", fontsize=7)
            inset.set_xlabel("East (mas)", fontsize=7, labelpad=0)
        else:
            t0 = timings(orbit(q))[0]
            x = ((obs[3][:, 0]-t0)/q[0]) % 1
            y = obs[3][:, 1]
            e = np.hypot(obs[3][:, 2], np.exp(q[14]))
            band(a, phase, rv)
            points(a, x, y, e)
            a.set_ylabel("RV (km/s)")
            points(d, x, y-velocity, e)
            d.set_ylabel("Residual (km/s)")
            d.set_xlabel("Orbital phase")
            a.set_xlim(-.03, 1.03)
            d.set_xticks([0, .25, .5, .75, 1.])
    fig.savefig(DATA/"fit.png", dpi=150)
    plt.close(fig)
    print("Displayed sign of cos i", 1-2*sign)


def timing():
    table = np.loadtxt(DATA/"timing.csv", delimiter=",", skiprows=1)
    left, right, n = table.T
    fig, ax = plt.subplots(figsize=(10, 2.55))
    fig.subplots_adjust(left=.089, right=.985, top=.955, bottom=.25)
    ax.bar(left, 100*n/sum(n), width=right-left, align="edge", color=BLUE)
    ax.axvline(0., color=ORANGE, lw=1.3, ls="--")
    ax.text(-.35, .92, "Survey epoch", transform=ax.get_xaxis_transform(), va="top",
            ha="right", color=ORANGE)
    ax.set_xlim(-15, 15)
    ax.set_xticks(np.arange(-15, 16, 3))
    ax.set_xlabel("Hours from the survey prediction at cycle 47")
    ax.set_ylabel("Draws per bin (%)")
    ax.grid(axis="y", alpha=.15)
    fig.savefig(DATA/"timing.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    joint()
    timing()

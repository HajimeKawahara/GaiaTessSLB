"""Shared prediction helpers. All time coordinates are barycentric BTJD TDB."""

import numpy as np
from numba import njit
from scipy.linalg import cho_factor, cho_solve
from . import WORK
from .common import read
from .orbit import light, elements, _EX, _WE, EARTH

INK = "#192433"
BLUE = "#07539a"
TEAL = "#008771"
ORANGE = "#df730f"
PINK = "#ba3379"
GREY = "#737f8d"


def style():
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "pdf.fonttype": 42,
            "font.size": 10,
            "axes.labelsize": 11,
            "axes.titleweight": "bold",
            "axes.titlepad": 10,
            "axes.titlesize": 11.5,
            "axes.labelcolor": INK,
            "text.color": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#96a1ad",
            "xtick.color": INK,
            "ytick.color": INK,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "legend.frameon": False,
            "legend.fontsize": 9,
            "lines.linewidth": 1.6,
            "axes.axisbelow": True,
            "savefig.facecolor": "white",
        }
    )


def writefig(fig, root, stem):
    import matplotlib.pyplot as plt

    for ext in ["pdf", "png"]:
        fig.savefig(
            root / (stem + "." + ext), dpi=205, bbox_inches="tight", pad_inches=0.12
        )
    plt.close(fig)


def posterior(name):
    d = read(WORK / name / "model.json")
    with np.load(WORK / name / "chains.npz") as z:
        p = dict(zip(d["keys"], z["q"].reshape(-1, len(d["keys"])).T))
    with np.load(WORK / name / "physical.npz") as z:
        p.update({k: z[k].reshape(-1) for k in z})
    return p


def stratified(q, n):
    """Every chain contributes equally."""
    assert n % len(q) == 0 and n <= q.shape[0] * q.shape[1]
    m = n // len(q)
    return np.ascontiguousarray(
        q[:, ((np.arange(m) + 0.5) * q.shape[1] / m).astype(int)].reshape(
            n, -1 if q.ndim == 3 else 1
        )
    )


def fold(t, front, P):
    return ((t - front) / P + 0.5) % 1 - 0.5


def clock(p):
    return [np.median(p[k]) for k in ("period", "t_front", "t_back")]


def noise(q, t, err):
    return np.diag(err**2 + np.exp(2 * q[18])) + np.exp(
        2 * q[19] - abs(t[:, None] - t) / np.exp(q[20])
    )


def local(q, block, flux, order=2):
    t, y, e, _, x = block.T
    L = cho_factor(noise(q, t, e))
    X = (0.02 * (1 + flux))[:, None] * np.vander(x, order + 1, increasing=True)
    Z = cho_solve(L, X).T
    baseline = X @ np.linalg.solve(np.eye(order + 1) + Z @ X, Z @ (y - flux))
    return y - baseline


@njit(cache=True)
def eval_curve(q, t, ex, rwd, depth, secondary=False):
    """A single event type. rwd is in solar units. ex can vary by datum."""
    orb = elements(q)
    u1 = 2 * np.sqrt(q[13]) * q[14]
    u2 = np.sqrt(q[13]) - u1
    dilute = 1 / (1 + q[15]) - depth
    return np.array(
        [
            light(t[i], ex[i], orb, q[7], rwd, u1, u2, depth, dilute, secondary, _EX, _WE)
            for i in range(len(t))
        ]
    )


@njit(cache=True)
def pulse(q, t, ex, r_earth):
    return eval_curve(q, t, ex, r_earth * EARTH, q[23] * 1e-6, False)


def band(x, axis=0):
    return np.quantile(x, [0.025, 0.16, 0.5, 0.84, 0.975], axis=axis)


def bounds(x):
    return dict(zip(["p025", "p16", "median", "p84", "p975"], band(x)))

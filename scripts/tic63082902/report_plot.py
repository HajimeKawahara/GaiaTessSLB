"""Compare signed amplitudes on identical time samples, including all shifted controls."""

import csv
import json
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

W = Path("results/followup/tic63082902")
OUT = W / sys.argv[1]
assert OUT.parent == W


def rows(file):
    with (W / file).open() as f:
        return list(csv.DictReader(f))


def plot():
    colors = ["#07539a", "#008771", "#ba3379", "#737f8d"]
    blue, green, pink, grey = colors
    ink = "#192433"
    plt.rcParams.update(
        {
            "pdf.fonttype": 42,
            "text.color": ink,
            "axes.labelcolor": ink,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#96a1ad",
            "xtick.color": ink,
            "ytick.color": ink,
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlepad": 10,
        }
    )
    fig, (a, b, c) = plt.subplots(
        1,
        3,
        figsize=(13.9, 4.9),
        gridspec_kw={"width_ratios": [0.87, 1.0, 1.16], "wspace": 0.43},
    )
    obs = json.loads((W / "signal/controls.json").read_text())["primary"]
    for i, v in enumerate(obs["events"]):
        a.errorbar(
            v["amplitude"],
            i,
            xerr=v["error"],
            fmt="o",
            ms=5,
            c=blue if v["sector"] < 70 else green,
            capsize=2,
        )
    a.axvspan(obs["amp"] - obs["se"], obs["amp"] + obs["se"], fc="#d6e9f8", alpha=0.63)
    a.axvline(obs["amp"], c=blue, lw=1.2)
    a.axvline(0, c=grey, ls=":", lw=1.3)
    a.set_yticks(
        range(len(obs["events"])),
        [f"S{v['sector']}    {v['cycle']:+d}" for v in obs["events"]],
    )
    a.invert_yaxis()
    a.set_xlabel("Signed amplitude  [ppm]")
    a.set_title("a    Individual pulses", loc="left")
    a.grid(axis="y", color="#e5eaef", lw=0.8)
    a.set_xlim(-170, 3520)
    raw = rows("signal/shifts.csv")
    x, y = np.array([[float(r[j]) for r in raw] for j in ("shift_days", "z")])
    b.axhspan(-1, 1, color="#e3f2fa")
    b.axhline(0, c=grey, lw=0.75)
    b.scatter(x, y, c=blue, s=9)
    b.scatter([0], [obs["z"]], s=36, color=pink)
    b.text(0.32, obs["z"], "Observed", color=pink, va="center")
    b.text(x[y.argmax()] - 0.19, y.max(), "S71", ha="right", va="center", color=blue)
    b.set_ylim(min(y) - 0.7, obs["z"] + 0.92)
    b.set_xlabel("Time shift  [days]")
    b.set_ylabel("Amplitude / formal error")
    b.set_title("b    Off-phase controls", loc="left")
    items = {
        r["model"]: r
        for r in rows("closure/amplitudes.csv")
        if r["estimator"] == "signed"
    }
    for i, (name, lab, col) in enumerate(
        [
            ("geometry", "PRF data", ink),
            ("geometry", "Geometric", blue),
            ("common", "XP + FUV", green),
            ("common_track", "Thick H", grey),
            ("large", "Large prior", pink),
            ("pipeline", "Pipeline data", ink),
            ("pipeline", "Geometric", blue),
            ("common_pipeline", "XP + FUV", green),
        ]
    ):
        v = items[name]
        if col == ink:
            m = float(v["observed"])
            lo = hi = float(v["formal_error"])
        else:
            m = float(v["median"])
            lo = m - float(v["p16"])
            hi = float(v["p84"]) - m
        c.errorbar(
            m,
            i,
            xerr=[[lo], [hi]],
            fmt="D" if col == ink else "o",
            ms=5.5,
            c=col,
            capsize=2,
        )
        c.text(
            0.005,
            i,
            lab,
            va="center",
            color=col,
            transform=c.get_yaxis_transform(),
            fontsize=9,
        )
    c.axhline(4.5, c=grey, ls=":", lw=1.0)
    c.set_yticks([])
    c.set_xticks([0, 500, 1000, 1500, 2000])
    c.set_xlim(-80, 2230)
    c.set_ylim(7.68, -0.7)
    c.set_xlabel("Same signed estimator  [ppm]")
    c.set_title("c    Data and predictions", loc="left")
    for ext in ["pdf", "png"]:
        fig.savefig(
            OUT / ("pulse_comparison." + ext),
            dpi=192,
            bbox_inches="tight",
            pad_inches=0.12,
            metadata={"CreationDate": None} if ext == "pdf" else {},
        )
    plt.close(fig)


if __name__ == "__main__":
    plot()

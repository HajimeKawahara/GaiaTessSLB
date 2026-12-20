"""Render the full-phase QLP SAP counterpart of Figure 3."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parent
STEM = "tic52869343_phasecurve"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, default=ROOT / "generated")
    args = parser.parse_args()
    out = args.outdir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    source = auxiliary = out
    packet_path = source / (STEM + "_full_phase_data.json")
    fold_path = source / (STEM + "_full_phase_fold.csv")
    curve_path = source / (STEM + "_intrinsic_curve.csv")
    packet = json.loads(packet_path.read_text())
    for path in [fold_path, curve_path]:
        assert packet["inputs_sha256"][path.name] == sha(path), path
    fold = np.genfromtxt(fold_path, delimiter=",", names=True)
    curve = np.genfromtxt(curve_path, delimiter=",", names=True)
    n = packet["display"]["phase_bins"]
    assert n == len(fold) == 220 and fold["phase"][n // 2] == 0
    assert np.all(np.isfinite(fold["data"])) and np.all(np.isfinite(fold["error"]))
    np.testing.assert_allclose(fold["phase"], np.arange(n) / n - .5, atol=1e-14, rtol=0)
    np.testing.assert_allclose(fold["data"] - fold["prediction"], fold["residual"], atol=1e-10, rtol=0)
    phase = np.linspace(-.5, .5, 2001)
    curves = {k: np.interp(phase % 1, curve["phase"], curve[k])
              for k in ["prediction", "beaming", "ellipsoidal", "lower", "upper"]}
    np.testing.assert_allclose(curves["prediction"], curves["beaming"] + curves["ellipsoidal"], atol=1e-10, rtol=0)
    plt.rcParams.update({"font.size": 21, "axes.labelsize": 22.5,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "figure.facecolor": "white"})
    pilot = packet["posterior"] == "pilot"
    dark, orange, blue, purple = "#0f172a", "#d97706", "#2563eb", "#a21caf"
    fig, (ax, residual) = plt.subplots(2, 1, figsize=(8.7, 7.1), sharex=True,
        layout="constrained", gridspec_kw={"height_ratios": [2.2, 1.2], "hspace": .04})
    ax.fill_between(phase, curves["lower"], curves["upper"], color=orange, alpha=.22, zorder=2)
    ax.plot(phase, curves["prediction"], color=orange, lw=1.9, label="Beaming + ellipsoidal" + (" (pilot)" if pilot else ""), zorder=4)
    ax.plot(phase, curves["beaming"], color=blue, ls="--", lw=1.7, label="Beaming", zorder=4)
    ax.plot(phase, curves["ellipsoidal"], color=purple, ls=":", lw=1.8, label="Ellipsoidal", zorder=4)
    ax.errorbar(fold["phase"], fold["data"], fold["error"], fmt="o", ms=2.6,
                color=dark, ecolor="#7b8491", elinewidth=.55, capsize=0, label="QLP SAP", zorder=3)
    ax.axhline(0, color=".75", lw=.6, zorder=0)
    ax.set(xlim=(-.5, .5), ylim=packet["display"]["main_y_limits"], ylabel="TESS flux (ppm)")
    ax.legend(frameon=False, fontsize=15.75, loc="lower center", bbox_to_anchor=(.5, .98), ncol=2, handlelength=2.0, columnspacing=1.)
    residual.errorbar(fold["phase"], fold["residual"], fold["error"], fmt="o", ms=2.6,
                      color=dark, ecolor="#7b8491", elinewidth=.55, capsize=0)
    residual.axhline(0, color=orange, lw=1.1)
    residual.set(xlabel="Orbital phase (primary pulse = 0)", ylabel="Residual (ppm)",
                 ylim=packet["display"]["residual_y_limits"])
    residual.yaxis.set_major_locator(MaxNLocator(4))
    for panel in [ax, residual]:
        panel.tick_params(labelsize=18)
    residual.set_xticks(np.linspace(-.5, .5, 5))
    assert len(fig.axes) == 2 and not ax.get_title()
    pdf = out / (STEM + "_prediction.pdf")
    png = auxiliary / (STEM + "_prediction.png")
    fig.savefig(pdf, dpi=200, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(png, dpi=200)
    plt.close(fig)
    receipt = dict(
        scope=packet["scope"], posterior=packet["posterior"],
        display=packet["display"], photometry=packet["photometry"],
        inputs_sha256={p.name: sha(p) for p in [packet_path, fold_path, curve_path]},
        renderer_sha256=sha(Path(__file__)),
        versions={"numpy": np.__version__, "matplotlib": matplotlib.__version__},
        checks={"input_hashes_match": True, "all_220_bins_displayed": True,
                "primary_at_zero_bin_centre": True, "no_title": True,
                "components_sum_to_total": True, "matched_residual_weights": True},
        outputs_sha256={p.name: sha(p) for p in [pdf, png]},
    )
    (auxiliary / (STEM + "_full_phase_provenance.json")).write_text(json.dumps(receipt, indent=2) + "\n")
    print(pdf)


if __name__ == "__main__":
    main()

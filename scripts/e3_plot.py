"""Quick-look figure for E3 from results/e3.json (run e3_calibration_budget.py first).

Lines are means over the 60 trials and bands the interquartile range, as in the
report's Fig. 5 and Table 2 (the report's own figure is drawn by paper_figures.py).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from blurcal import config as C
from blurcal import plotstyle as ps

import matplotlib.pyplot as plt

K_LIST = [3, 4, 5, 6, 8, 12, 16]
K_TWODIST = [4, 6, 8, 12]


def main():
    ps.apply()
    S = json.loads((C.RESULTS_DIR / "e3.json").read_text())

    def series(kind, ks, strat, metric):
        e = [S["configs"].get(f"{kind}|{k}|{strat}", {}).get(metric) for k in ks]
        nan = {"mean": np.nan, "q25": np.nan, "q75": np.nan}
        e = [x or nan for x in e]
        return (np.array([x["mean"] for x in e]), np.array([x["q25"] for x in e]), np.array([x["q75"] for x in e]))

    def band(ax, ks, kind, strat, metric, color, label, ls="-", marker="o"):
        m, lo, hi = series(kind, ks, strat, metric)
        ax.fill_between(ks, lo, hi, color=color, alpha=0.15, lw=0)
        ax.plot(ks, m, ls, marker=marker, color=color, ms=4, label=label)

    fig, axs = plt.subplots(1, 3, figsize=(11.8, 3.7), constrained_layout=True)
    xt = [3, 4, 6, 8, 12, 16]

    # a: radius error against number of captures
    ax = axs[0]
    band(ax, K_LIST, "softdisk", "random", "radius_err_mean_px", ps.MUTED, "Random captures")
    band(ax, K_LIST, "softdisk", "spread", "radius_err_mean_px", ps.AQUA, "Spread over blur size")
    band(ax, K_TWODIST, "softdisk", "twodist", "radius_err_mean_px", ps.YELLOW, "Two distances x k/2 lens positions",
         marker="s")
    full = S["full_budget"]["softdisk"]["radius_err_mean_px"]
    ax.axhline(full, color=ps.INK, lw=1.0, ls="--")
    ax.annotate(f"all 60 captures: {full:.2f} px", (2.9, full), xytext=(0, -11), textcoords="offset points", ha="left",
                fontsize=8, color=ps.INK2)
    ax.set_xscale("log")
    ax.set_xticks(xt, [str(v) for v in xt])
    ax.minorticks_off()
    ax.set_xlim(2.7, 18)
    ax.set_yscale("log")                   # the means at k = 3 are above 1.5 px
    ax.set_yticks([0.1, 0.2, 0.5, 1, 2], ["0.1", "0.2", "0.5", "1", "2"])
    ax.minorticks_off()
    ax.set_ylim(0.1, 3.2)
    ax.set_xlabel("Calibration captures k")
    ax.set_ylabel("Radius error on held-out distances (px)")
    ax.set_title("a  Disk radius error against budget")
    ax.legend(loc="upper right", fontsize=7)

    # b: which captures to take
    ax = axs[1]
    for strat, col, label in (("near", ps.RED, f"Near focus (r < {S['near_px']:g} px)"), ("random", ps.MUTED, "Random"),
                              ("spread", ps.AQUA, "Spread over blur size"),
                              ("far", ps.VIOLET, f"Far from focus (r > {S['far_px']:g} px)")):
        m, _, _ = series("softdisk", K_LIST, strat, "radius_err_mean_px")
        ax.plot(K_LIST, m, "-o", color=col, ms=4, label=label)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(xt, [str(v) for v in xt])
    ax.set_yticks([0.2, 0.5, 1, 2, 5], ["0.2", "0.5", "1", "2", "5"])
    ax.minorticks_off()
    ax.set_xlabel("Calibration captures k")
    ax.set_ylabel("Radius error (px, log scale)")
    ax.set_title("b  Which captures to take")
    ax.legend(loc="upper right", fontsize=7)

    # c: PSF error of the two models
    ax = axs[2]
    band(ax, K_LIST, "softdisk", "random", "psf_rel_l2", ps.BLUE, "Soft-edged disk")
    band(ax, K_LIST, "gaussian", "random", "psf_rel_l2", ps.ORANGE, "Gaussian")
    ax.set_xscale("log")
    ax.set_xticks(xt, [str(v) for v in xt])
    ax.minorticks_off()
    ax.set_ylim(0, None)
    ax.set_xlabel("Calibration captures k (random)")
    ax.set_ylabel("Relative L2 distance to measured PSF")
    ax.set_title("c  Predicted PSF error by model")
    ax.legend(loc="upper right")
    ps.save(fig, C.FIG_DIR / "e3_calibration_budget.png")


if __name__ == "__main__":
    main()

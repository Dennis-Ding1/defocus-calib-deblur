"""Figures for E4 from the saved results of e4_synthetic.py and e4_real.py."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from blurcal import config as C
from blurcal import plotstyle as ps

import matplotlib.pyplot as plt

SHOW = ["none", "reuse", "gaussian", "softdisk", "measured"]
LABEL = {"none": "No deblurring", "reuse": "Direct reuse (other distance)", "gaussian": "Gaussian model",
         "softdisk": "Soft-edged disk model", "measured": "Measured PSF"}
COLOR = {"none": ps.MUTED, "reuse": ps.AQUA, "gaussian": ps.ORANGE, "softdisk": ps.BLUE,
         "measured": ps.INK}


def main():
    ps.apply()
    L = C.LENS_POSITIONS
    syn = np.load(C.PROC_DIR / "e4_synthetic.npz")
    real = np.load(C.PROC_DIR / "e4_real.npz")
    Ssyn = json.loads((C.RESULTS_DIR / "e4_synthetic.json").read_text())
    Sreal = json.loads((C.RESULTS_DIR / "e4_real.json").read_text())

    fig, axs = plt.subplots(1, 3, figsize=(12.2, 3.9), constrained_layout=True)

    # a: synthetic, PSNR against lens position (mean over the three held-out distances and six images)
    ax = axs[0]
    lens_idx = np.array([k for _, k in Ssyn["settings"]]).reshape(3, -1)
    for cond in SHOW:
        key = "none" if cond == "none" else f"admm_{cond}"
        y = syn[key].reshape(3, -1).mean(axis=0)
        ax.plot(L[lens_idx[0]], y, "-o", ms=3.5, color=COLOR[cond], label=LABEL[cond])
    ax.set_xlabel("iOS lens position L")
    ax.set_ylabel("PSNR (dB)")
    ax.set_title("a  Synthetic blur on natural images")
    ax.legend(loc="upper left", fontsize=7)

    # b: real captures, PSNR against lens position (mean over test distances and both patterns)
    ax = axs[1]
    rows, test = real["rows"], real["is_test"]
    for cond in SHOW:
        key = "none" if cond == "none" else f"admm_{cond}"
        y = np.array([real[key][test & (rows[:, 2] == k)].mean() if (test & (rows[:, 2] == k)).sum() >= 4 else np.nan
                      for k in range(C.N_LENS)])
        ok = np.isfinite(y)
        ax.plot(L[ok], y[ok], "-o", ms=3.5, color=COLOR[cond], label=LABEL[cond])
    ax.set_xlabel("iOS lens position L")
    ax.set_ylabel("PSNR against in-focus capture (dB)")
    ax.set_title("b  Real defocused captures")

    # c: PSNR lost relative to the measured PSF, defocused settings only
    ax = axs[2]
    conds = ["reuse", "gaussian", "softdisk"]
    x = np.arange(len(conds))
    wbar = 0.36
    for S, off, hatch, lab in ((Ssyn, -wbar / 2 - 0.01, None, "Synthetic"), (Sreal, wbar / 2 + 0.01, "////", "Real")):
        gap = [S["admm"]["measured"]["psnr_defocused"] - S["admm"][c]["psnr_defocused"] for c in conds]
        bars = ax.bar(x + off, gap, wbar, color=[COLOR[c] for c in conds], hatch=hatch, edgecolor=ps.SURFACE, lw=0.8)
        for xi, v in zip(x + off, gap):
            ax.annotate(f"{v:.1f}", (xi, max(v, 0)), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=7,
                        color=ps.INK2)
    ax.axhline(0, color=ps.AXIS, lw=0.8)
    ax.set_xticks(x, ["Direct\nreuse", "Gaussian\nmodel", "Soft disk\nmodel"])
    ax.set_ylabel("PSNR below measured PSF (dB)")
    ax.set_title("c  Cost of each PSF, defocused settings")
    ax.grid(axis="x", visible=False)
    handles = [plt.Rectangle((0, 0), 1, 1, fc=ps.MUTED, ec=ps.SURFACE), plt.Rectangle((0, 0), 1, 1, fc=ps.MUTED, ec=ps.SURFACE, hatch="////")]
    ax.legend(handles, ["Synthetic", "Real captures"], loc="upper right")
    ps.save(fig, C.FIG_DIR / "e4_deconvolution.png")

    # ---- image comparison ----
    fig, axs = plt.subplots(2, 5, figsize=(12.2, 4.9), constrained_layout=True)
    panels = [
        (syn, [("example_sharp", "Sharp original"), ("example_blurred", "Blurred + noise"), ("example_gaussian", "Gaussian model"),
               ("example_softdisk", "Soft-edged disk model"), ("example_measured", "Measured PSF")], (slice(60, 260), slice(140, 420)),
         "Synthetic"),
        (real, [("example_reference", "In-focus capture"), ("example_blurred", "Defocused capture"), ("example_gaussian", "Gaussian model"),
                ("example_softdisk", "Soft-edged disk model"), ("example_measured", "Measured PSF")], (slice(240, 400), slice(220, 440)),
         "Real"),
    ]
    for r, (data, items, crop, row_label) in enumerate(panels):
        for c, (key, title) in enumerate(items):
            ax = axs[r, c]
            ax.imshow(np.clip(data[key][crop], 0, 1), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.set_title(f"{row_label}: {title}" if c == 0 else title, fontsize=9)
    ps.save(fig, C.FIG_DIR / "e4_examples.png")


if __name__ == "__main__":
    main()

"""Figures 2-8 of the report, drawn at print size from the saved results.

The quick-look figures written by the experiment scripts (results/figures/*.png)
are laid out for a screen, about 12 inches wide; in a two-column paper they
would print with 5-point text. This script redraws the panels at the paper's
text width (6.875 in) with 7-point text and short panel titles, since the
captions carry the explanation. It reads only saved outputs (results/*.json,
results/*.npz, data/processed/*.npz) and, for two figures, the cached captures:
the overview (Fig. 2) shows photographs, and the depth-from-defocus cost curve
of Fig. 8a is recomputed for one patch set with the code of
e5_depth_from_defocus.py. Fig. 1 of the report is a TikZ drawing, not a plot.

    python scripts/paper_figures.py                   all figures
    python scripts/paper_figures.py e1 e2 e3 e4       some figures (these need no raw data)
    python scripts/paper_figures.py --out DIR --pdf-only

Outputs results/figures/report/<name>.pdf (as in the report) and <name>.png (for the README)
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from blurcal import config as C
from blurcal import dataset, plotstyle as ps, ruler
from blurcal.fit import RHO, fit_profile, model_profile
from blurcal.lensmodel import LensModel
from blurcal.nonparam import RadialPSF, psf_distance
from blurcal.rawio import load_normalized

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

OUT = C.FIG_DIR / "report"     # changed by --out
PNG = True                     # also write a PNG copy of each figure; --pdf-only turns it off
PNG_DPI = 250
W = 6.875            # \textwidth of the CVPR template, inches
WHITE = "#ffffff"


def style():
    ps.apply()
    plt.rcParams.update({
        "figure.facecolor": WHITE, "axes.facecolor": WHITE, "savefig.facecolor": WHITE,
        "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.2,
        "lines.linewidth": 1.2, "lines.markersize": 3,
        "axes.linewidth": 0.6, "grid.linewidth": 0.4,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2, "ytick.major.size": 2,
        "xtick.major.pad": 1.5, "ytick.major.pad": 1.5, "axes.labelpad": 2,
        "legend.handlelength": 1.6, "legend.borderaxespad": 0.3, "legend.labelspacing": 0.3,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.01, "pdf.fonttype": 42,
    })


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None})     # no time stamp: reruns give identical files
    if PNG:
        fig.savefig(OUT / f"{name}.png", dpi=PNG_DPI)
    plt.close(fig)
    print("wrote", str(OUT / f"{name}.pdf") + (" and .png" if PNG else ""))


def bare(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)


# ---------------------------------------------------------------- data overview
def fig_overview():
    Z = dataset.load_zones()
    geo = dataset.load_geometry()
    dist, d = "t7", C.DISTANCES.index("t7")
    cen = np.load(C.PROC_DIR / f"dots_{dist}.npz")["centres"]
    L = C.LENS_POSITIONS
    fig = plt.figure(figsize=(W, 1.9), constrained_layout=True)
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.02, hspace=0.04)
    gs = GridSpec(2, 12, figure=fig, height_ratios=[1, 1.25])

    ax = fig.add_subplot(gs[:, 0:4])
    k = 3
    ax.imshow(np.clip(load_normalized(dist, "9-dots", k), 0, 1), cmap="gray", vmin=0, vmax=1)
    c = cen[k].reshape(-1, 2)
    ax.plot(c[:, 0], c[:, 1], "+", color=ps.ORANGE, ms=3.2, mew=0.7)
    bare(ax)
    ax.set_title(f"(a) Dot grid, 25.9 cm, L = {L[k]:.2f}")

    i, j = 4, 6
    ks = [0, 4, 7, 9, 13]
    for n, kk in enumerate(ks):
        ax = fig.add_subplot(gs[0, 4 + n])
        cx, cy = cen[kk, i, j]
        img = load_normalized(dist, "9-dots", kk)
        h = 70
        ax.imshow(np.clip(img[int(cy) - h:int(cy) + h, int(cx) - h:int(cx) + h], 0, 1), cmap="gray", vmin=0, vmax=1)
        bare(ax)
        ax.set_title(("(b) " if n == 0 else "") + f"L = {L[kk]:.2f}", fontsize=6.5)

    ax = fig.add_subplot(gs[1, 4:9])
    ramp = ["#0d366b", "#256abf", "#5598e7", ps.INK, ps.ORANGE]
    for n, kk in enumerate(ks):
        ax.plot(RHO, Z["profile"][d, kk, 0, 0], color=ramp[n], lw=1.0, label=f"L = {L[kk]:.2f}")
    R = Z["R"][d, 9, 0, 0]
    ax.set_xlim(R - 24, R + 24)
    ax.set_xlabel("Distance from dot centre (px)")
    ax.set_ylabel("Normalised intensity")
    ax.set_title("(c) Edge profiles, centre zone")
    ax.legend(loc="upper right", fontsize=5.8)

    ax = fig.add_subplot(gs[0, 9:12])
    near = "t10"
    kfoc = int(np.argmin(np.abs(L - geo["distances"][near]["L_star"])))
    crop = ruler.mosaic_crop(C.RAW_DIR / near / "white" / f"{3 * kfoc}.dng", n=1024)
    ax.imshow(crop[488:536, 456:568], cmap="gray", interpolation="nearest")
    bare(ax)
    ax.set_title("(d) Monitor pixels in focus")

    ax = fig.add_subplot(gs[1, 9:12])
    z = np.array([geo["distances"][n]["z_mm"] for n in C.DISTANCES])
    order = np.argsort(z)
    ax.plot(np.arange(7), z[order], "-o", color=ps.BLUE, ms=2.5)
    for n in range(6):
        ax.annotate(f"+{z[order][n + 1] - z[order][n]:.0f}", (n + 0.5, 0.5 * (z[order][n] + z[order][n + 1])),
                    xytext=(2, -8), textcoords="offset points", ha="center", fontsize=5.5, color=ps.INK2)
    ax.set_xticks(np.arange(7), [C.DISTANCES[i] for i in order], fontsize=5.8)
    ax.set_ylim(190, 310)
    ax.set_xlabel("Capture folder")
    ax.set_ylabel("Distance (mm)")
    ax.set_title("(e) Distances from the grid")
    save(fig, "overview")


# ---------------------------------------------------------------- E1
def fig_e1():
    Z = dataset.load_zones()
    z_mm, L = Z["z_mm"], C.LENS_POSITIONS
    e1 = json.loads((C.RESULTS_DIR / "e1.json").read_text())
    r = np.load(C.PROC_DIR / "e1_radius.npz")
    r_meas, D, r_pred, r_norm = r["r_meas"], r["defocus"], r["r_pred"], r["r_norm"]
    resid = r_meas - r_pred
    A = e1["model"]["A"]
    z_blur = np.array(e1["focus_map_test"]["z_from_blur_mm"])
    order = np.argsort(z_mm)
    colour = {dd: ps.DISTANCE_RAMP[i] for i, dd in enumerate(order)}

    fig, axs = plt.subplots(1, 4, figsize=(W, 1.75), constrained_layout=True,
                            gridspec_kw={"width_ratios": [1, 1, 1, 0.82]})
    ax = axs[0]
    for dd in order:
        ax.plot(L, r_meas[dd], "-o", color=colour[dd], ms=2.2, lw=0.9)
    ax.set_xlabel("iOS lens position L")
    ax.set_ylabel("Disk radius r (px)")
    ax.set_title("(a) Radius against lens position")
    ax.set_ylim(0, None)

    ax = axs[1]
    dd_ = np.linspace(D.min(), D.max(), 200)
    ax.plot(dd_, A * np.abs(dd_), color=ps.INK, lw=0.9, zorder=1, label=f"A|D|, A = {A:.2f} px/dpt")
    for dd in order:
        ax.plot(D[dd], r_norm[dd], "o", color=colour[dd], ms=2.2, zorder=2)
    ax.set_xlabel("Defocus D (dioptres)")
    ax.set_ylabel(r"$r\,A/A(L)$ (px)")
    ax.set_title("(b) Radius against defocus")
    ax.set_ylim(0, None)
    ax.legend(loc="upper center", fontsize=5.8)

    ax = axs[2]
    ax.axhline(0, color=ps.AXIS, lw=0.6)
    for dd in order:
        ax.plot(D[dd], resid[dd], "-o", color=colour[dd], ms=2, lw=0.7)
    ax.set_xlabel("Defocus D (dioptres)")
    ax.set_ylabel("Measured − predicted r (px)")
    ax.set_title(f"(c) Residual, RMS {e1['radius_residual_px']['rms']:.2f} px")
    ax.set_ylim(-0.85, 0.85)

    ax = axs[3]
    lo, hi = 192, 306
    ax.plot([lo, hi], [lo, hi], color=ps.INK, lw=0.7)
    for dd in order:
        ax.plot(z_mm[dd], z_blur[dd], "o", color=colour[dd], ms=4, mec=WHITE, mew=0.6)
    ax.set_xlabel("Distance, pixel grid (mm)")
    ax.set_ylabel("Distance, from blur (mm)")
    ax.set_title("(d) Blur vs. grid distance")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_xticks([200, 250, 300])
    ax.set_yticks([200, 250, 300])
    handles = [plt.Line2D([], [], marker="o", ls="", ms=3, color=colour[dd], label=f"{z_mm[dd] / 10:.1f} cm") for dd in order]
    fig.legend(handles=handles, loc="outside lower center", ncol=7, fontsize=6, title="Object distance z",
               title_fontsize=6, columnspacing=1.2, handletextpad=0.2)
    save(fig, "e1")


# ---------------------------------------------------------------- E2
def fig_e2():
    Z = dataset.load_zones()
    z_mm, L = Z["z_mm"], C.LENS_POSITIONS
    model = LensModel(**json.loads((C.RESULTS_DIR / "model_full.json").read_text()))
    D = 1000.0 / z_mm[:, None] - (model.a + model.b * L[None, :])
    est = RadialPSF()
    nodes = est.nodes
    psf_err = {m: np.full((7, 15), np.nan) for m in ("gaussian", "softdisk")}
    for d in range(7):
        for k in range(15):
            h = Z["np_h"][d, k, 0, 0]
            if not np.isfinite(h).all():
                continue
            hg = est.model_values("gaussian", (Z["gauss_sigma"][d, k, 0, 0],))
            hd = est.model_values("softdisk", (Z["disk_r"][d, k, 0, 0], Z["disk_s"][d, k, 0, 0]))
            psf_err["gaussian"][d, k] = psf_distance(hg, h, nodes)
            psf_err["softdisk"][d, k] = psf_distance(hd, h, nodes)
    g_rms, d_rms, n_rms = (Z[key][:, :, :, 0] * 100 for key in ("gauss_rms", "disk_rms", "np_rms"))
    r_c, s_c = Z["disk_r"][:, :, 0, 0], Z["disk_s"][:, :, 0, 0]
    sep = r_c > 3.5
    pm = dataset.monitor_pixel_px()[:, None] * np.ones((1, 15))
    s_lens = np.sqrt(np.clip(s_c ** 2 - (model.kt * pm) ** 2, 0, None))

    fig, axs = plt.subplots(1, 4, figsize=(W, 1.7), constrained_layout=True)
    d0, k = 3, 0
    y, R = Z["profile"][d0, k, 0, 0], Z["R"][d0, k, 0, 0]
    w = Z["weight"][d0, k, 0, 0]
    g = fit_profile(y, w, R, "gaussian", fit_R=True)
    sd = fit_profile(y, w, R, "softdisk", fit_R=True)
    fg = model_profile(g["R"], "gaussian", g["params"], g["a"], g["b"])
    fd = model_profile(sd["R"], "softdisk", sd["params"], sd["a"], sd["b"])

    ax = axs[0]
    ax.axhline(0, color=ps.AXIS, lw=0.6)
    ax.plot(RHO, 100 * (y - fg), color=ps.ORANGE, lw=0.8, label=f"Gaussian, RMS {100 * g['rms']:.2f}%")
    ax.plot(RHO, 100 * (y - fd), color=ps.BLUE, lw=0.8, label=f"Soft disk, RMS {100 * sd['rms']:.2f}%")
    ax.set_xlim(R - 26, R + 26)
    ax.set_ylim(-3, 3.6)
    ax.set_xlabel("Distance from dot centre (px)")
    ax.set_ylabel("Data − fit (% of contrast)")
    ax.set_title(f"(a) Edge fit residual, D = {D[d0, k]:+.1f} dpt")
    ax.legend(loc="upper right", fontsize=5.6)

    ax = axs[1]
    for kk in (0, 4, 13):
        h = Z["np_h"][d0, kk, 0, 0]
        hd = est.model_values("softdisk", (Z["disk_r"][d0, kk, 0, 0], Z["disk_s"][d0, kk, 0, 0]))
        hg = est.model_values("gaussian", (Z["gauss_sigma"][d0, kk, 0, 0],))
        scale = np.pi * Z["disk_r"][d0, kk, 0, 0] ** 2
        ax.plot(nodes, h * scale, color=ps.INK, lw=1.1, label="Measured" if kk == 0 else None)
        ax.plot(nodes, hd * scale, color=ps.BLUE, lw=0.9, ls="--", label="Soft-edged disk" if kk == 0 else None)
        ax.plot(nodes, hg * scale, color=ps.ORANGE, lw=0.9, ls=":", label="Gaussian" if kk == 0 else None)
        ax.annotate(f"{D[d0, kk]:+.1f}", (Z["disk_r"][d0, kk, 0, 0], 0.5), xytext=(2, 0), textcoords="offset points",
                    fontsize=5.6, color=ps.INK2)
    ax.set_xlim(0, 22)
    ax.set_xlabel("Radius in the PSF (px)")
    ax.set_ylabel(r"PSF height $\times\ \pi r^2$")
    ax.set_title("(b) Measured PSFs are flat-topped")
    ax.legend(loc="upper right", fontsize=5.6)

    ax = axs[2]
    for name in ("gaussian", "softdisk"):
        ax.plot(D.ravel(), psf_err[name].ravel(), "o", ms=2.0, color=ps.MODEL_COLOR[name], label=ps.MODEL_LABEL[name])
    ax.set_xlabel("Defocus D (dioptres)")
    ax.set_ylabel("Rel. L2 distance to measured")
    ax.set_title("(c) Distance to measured PSF")
    ax.set_ylim(0, 0.42)
    ax.legend(loc="upper center", ncol=2, fontsize=5.6, columnspacing=0.8)

    ax = axs[3]
    order = np.argsort(z_mm)
    for i, d in enumerate(order):
        m = sep[d]
        ax.plot(D[d][m], s_lens[d][m], "o", ms=2.0, color=ps.DISTANCE_RAMP[i])
    ax.set_xlabel("Defocus D (dioptres)")
    ax.set_ylabel("Edge width s (px)")
    ax.set_title("(d) Edge softness, lens only")
    ax.set_ylim(0, None)
    ax.annotate("light to dark:\nnear to far", (0.04, 0.06), xycoords="axes fraction", fontsize=5.6, color=ps.INK2)
    save(fig, "e2")


# ---------------------------------------------------------------- E3
def fig_e3():
    S = json.loads((C.RESULTS_DIR / "e3.json").read_text())
    K_LIST, K_TWO = [3, 4, 5, 6, 8, 12, 16], [4, 6, 8, 12]
    xt = [3, 4, 6, 8, 12, 16]

    def series(kind, ks, strat, metric):
        e = [S["configs"].get(f"{kind}|{k}|{strat}", {}).get(metric) for k in ks]
        nan = {"mean": np.nan, "q25": np.nan, "q75": np.nan}
        e = [x or nan for x in e]
        return (np.array([x["mean"] for x in e]), np.array([x["q25"] for x in e]), np.array([x["q75"] for x in e]))

    def band(ax, ks, kind, strat, metric, color, label, marker="o"):
        m, lo, hi = series(kind, ks, strat, metric)
        ax.fill_between(ks, lo, hi, color=color, alpha=0.15, lw=0)
        ax.plot(ks, m, "-", marker=marker, color=color, ms=2.8, label=label)

    def logx(ax):
        ax.set_xscale("log")
        ax.set_xticks(xt, [str(v) for v in xt])
        ax.minorticks_off()

    fig, axs = plt.subplots(1, 3, figsize=(W, 1.65), constrained_layout=True)
    ax = axs[0]
    band(ax, K_LIST, "softdisk", "random", "radius_err_mean_px", ps.MUTED, "Random")
    band(ax, K_LIST, "softdisk", "spread", "radius_err_mean_px", ps.AQUA, "Spread over r")
    band(ax, K_TWO, "softdisk", "twodist", "radius_err_mean_px", ps.YELLOW, "Two distances", marker="s")
    full = S["full_budget"]["softdisk"]["radius_err_mean_px"]
    ax.axhline(full, color=ps.INK, lw=0.7, ls="--")
    ax.annotate(f"all 60 captures: {full:.2f} px", (2.9, full), xytext=(0, -8), textcoords="offset points",
                fontsize=5.6, color=ps.INK2)
    logx(ax)
    ax.set_yscale("log")
    ax.set_yticks([0.1, 0.2, 0.5, 1, 2], ["0.1", "0.2", "0.5", "1", "2"])
    ax.minorticks_off()
    ax.set_xlim(2.7, 18)
    ax.set_ylim(0.1, 3.2)
    ax.set_xlabel("Calibration captures k")
    ax.set_ylabel("Radius error, held out (px)")
    ax.set_title("(a) Error against budget")
    ax.legend(loc="upper right")

    ax = axs[1]
    for strat, col, label in (("near", ps.RED, "Near focus (r < 4 px)"), ("random", ps.MUTED, "Random"),
                              ("spread", ps.AQUA, "Spread over r"), ("far", ps.VIOLET, "Far from focus (r > 8 px)")):
        m, _, _ = series("softdisk", K_LIST, strat, "radius_err_mean_px")
        ax.plot(K_LIST, m, "-o", color=col, ms=2.8, label=label)
    logx(ax)
    ax.set_yscale("log")
    ax.set_yticks([0.2, 0.5, 1, 2, 5], ["0.2", "0.5", "1", "2", "5"])
    ax.minorticks_off()
    ax.set_xlabel("Calibration captures k")
    ax.set_ylabel("Radius error (px, log)")
    ax.set_ylim(0.14, 12)
    ax.set_title("(b) Which captures to take")
    ax.legend(loc="upper center", fontsize=5.6, ncol=2, columnspacing=0.8)

    ax = axs[2]
    band(ax, K_LIST, "softdisk", "random", "psf_rel_l2", ps.BLUE, "Soft-edged disk")
    band(ax, K_LIST, "gaussian", "random", "psf_rel_l2", ps.ORANGE, "Gaussian")
    logx(ax)
    ax.set_ylim(0, None)
    ax.set_xlabel("Calibration captures k (random)")
    ax.set_ylabel("Rel. L2 distance to measured")
    ax.set_title("(c) PSF error by model")
    ax.legend(loc="upper right")
    save(fig, "e3")


# ---------------------------------------------------------------- E4
SHOW = ["none", "reuse", "gaussian", "softdisk", "measured"]
LABEL = {"none": "No deblurring", "reuse": "Direct reuse", "gaussian": "Gaussian model",
         "softdisk": "Soft-edged disk model", "measured": "Measured PSF"}
COLOR = {"none": ps.MUTED, "reuse": ps.AQUA, "gaussian": ps.ORANGE, "softdisk": ps.BLUE, "measured": ps.INK}


def fig_e4():
    L = C.LENS_POSITIONS
    syn = np.load(C.PROC_DIR / "e4_synthetic.npz")
    real = np.load(C.PROC_DIR / "e4_real.npz")
    Ssyn = json.loads((C.RESULTS_DIR / "e4_synthetic.json").read_text())
    Sreal = json.loads((C.RESULTS_DIR / "e4_real.json").read_text())

    fig, axs = plt.subplots(1, 3, figsize=(W, 1.7), constrained_layout=True)
    ax = axs[0]
    lens_idx = np.array([k for _, k in Ssyn["settings"]]).reshape(3, -1)
    for cond in SHOW:
        key = "none" if cond == "none" else f"admm_{cond}"
        ax.plot(L[lens_idx[0]], syn[key].reshape(3, -1).mean(axis=0), "-o", ms=2.4, color=COLOR[cond], label=LABEL[cond])
    ax.set_xlabel("iOS lens position L")
    ax.set_ylabel("PSNR (dB)")
    ax.set_title("(a) Synthetic blur, ADMM-TV")
    ax.set_ylim(15.5, 31.8)
    ax.legend(loc="lower center", fontsize=5.6, ncol=2, columnspacing=0.8)

    ax = axs[1]
    rows, test = real["rows"], real["is_test"]
    for cond in SHOW:
        key = "none" if cond == "none" else f"admm_{cond}"
        y = np.array([real[key][test & (rows[:, 2] == k)].mean() if (test & (rows[:, 2] == k)).sum() >= 4 else np.nan
                      for k in range(C.N_LENS)])
        ok = np.isfinite(y)
        ax.plot(L[ok], y[ok], "-o", ms=2.4, color=COLOR[cond], label=LABEL[cond])
    ax.set_xlabel("iOS lens position L")
    ax.set_ylabel("PSNR vs. in-focus capture (dB)")
    ax.set_title("(b) Real captures, ADMM-TV")

    ax = axs[2]
    conds = ["reuse", "gaussian", "softdisk"]
    x = np.arange(len(conds))
    wbar = 0.36
    for S, off, hatch in ((Ssyn, -wbar / 2 - 0.01, None), (Sreal, wbar / 2 + 0.01, "////")):
        gap = [S["admm"]["measured"]["psnr_defocused"] - S["admm"][c]["psnr_defocused"] for c in conds]
        ax.bar(x + off, gap, wbar, color=[COLOR[c] for c in conds], hatch=hatch, edgecolor=WHITE, lw=0.5)
        for xi, v in zip(x + off, gap):
            ax.annotate(f"{v:.1f}", (xi, max(v, 0)), xytext=(0, 1.5), textcoords="offset points", ha="center",
                        fontsize=5.6, color=ps.INK2)
    ax.axhline(0, color=ps.AXIS, lw=0.6)
    ax.set_xticks(x, ["Direct reuse", "Gaussian", "Soft disk"])
    ax.set_ylabel("PSNR below measured PSF (dB)")
    ax.set_title(r"(c) Loss at $|D| > 1.5$ dpt")
    ax.grid(axis="x", visible=False)
    handles = [plt.Rectangle((0, 0), 1, 1, fc=ps.MUTED, ec=WHITE),
               plt.Rectangle((0, 0), 1, 1, fc=ps.MUTED, ec=WHITE, hatch="////")]
    ax.legend(handles, ["Synthetic", "Real"], loc="upper right")
    save(fig, "e4")


def fig_e4_examples():
    syn = np.load(C.PROC_DIR / "e4_synthetic.npz")
    real = np.load(C.PROC_DIR / "e4_real.npz")
    panels = [
        (syn, [("example_sharp", "Sharp original"), ("example_blurred", "Blurred, 1% noise"),
               ("example_gaussian", "Gaussian model"), ("example_softdisk", "Soft-edged disk model"),
               ("example_measured", "Measured PSF")], (slice(70, 250), slice(140, 420))),
        (real, [("example_reference", "In-focus capture"), ("example_blurred", "Defocused capture"),
                ("example_gaussian", "Gaussian model"), ("example_softdisk", "Soft-edged disk model"),
                ("example_measured", "Measured PSF")], (slice(250, 390), slice(220, 440))),
    ]
    fig, axs = plt.subplots(2, 5, figsize=(W, 2.1), constrained_layout=True)
    fig.get_layout_engine().set(w_pad=0.01, h_pad=0.01, wspace=0.01, hspace=0.03)
    for r, (data, items, crop) in enumerate(panels):
        for c, (key, title) in enumerate(items):
            ax = axs[r, c]
            ax.imshow(np.clip(data[key][crop], 0, 1), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            bare(ax)
            ax.set_title(title, fontsize=6.5, loc="center", fontweight="normal")
        axs[r, 0].set_ylabel(["Synthetic", "Real"][r], fontsize=7, fontweight="semibold", color=ps.INK)
    save(fig, "e4_examples")


# ---------------------------------------------------------------- E5
def _e5_module():
    spec = importlib.util.spec_from_file_location("e5", ROOT / "scripts" / "e5_depth_from_defocus.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def fig_e5():
    from blurcal import align
    from blurcal.psfs import PSFBank

    E = _e5_module()
    S = json.loads((C.RESULTS_DIR / "e5_dfd.json").read_text())
    L = C.LENS_POSITIONS
    k1, k2 = E.PAIRS[0]
    bank = PSFBank()
    model = bank.calibrate("softdisk", bank.calibration_set(folders=E.CAL_FOLDERS))
    beta, c0, _ = E.breathing(E.CAL_FOLDERS)
    scale = float(np.exp(-beta * (L[k1] - L[k2])))
    stacks = E.transfer_stacks(model, L[k1], L[k2], scale)
    I1 = load_normalized(E.REF_FOLDER, E.PATTERNS[0], k1)
    I2 = align.warp_to(load_normalized(E.REF_FOLDER, E.PATTERNS[0], k2), scale, c0 * (1.0 - scale), (C.H, C.W))
    _, curves = E.estimate(stacks, I1, I2)
    z_true = np.array(S["true_mm"])
    ref_i = S["test_folders"].index(E.REF_FOLDER)
    P = np.load(C.RESULTS_DIR / "e5_all_pairs.npz")            # dioptres, (pair, distance, patch)
    B = json.loads((C.RESULTS_DIR / "e6_blind_distance.json").read_text())
    name_of = {"gaussian": "Gaussian", "softdisk": "Soft disk"}

    fig, axs = plt.subplots(1, 4, figsize=(W, 1.75), constrained_layout=True,
                            gridspec_kw={"width_ratios": [1, 0.82, 0.95, 1]})
    ax = axs[0]
    for cv in curves:
        ax.plot(1000.0 / E.DPT, cv, color=ps.BLUE, lw=0.6, alpha=0.75)
    ax.axvline(z_true[ref_i], color=ps.INK, lw=0.8, ls="--")
    ax.annotate("true", (z_true[ref_i], 0.96), xycoords=("data", "axes fraction"), xytext=(2, 0),
                textcoords="offset points", fontsize=5.8, color=ps.INK2, va="top")
    ax.set_xlim(200, 330)
    ax.set_ylim(0.9, 6)
    ax.set_xlabel("Candidate distance (mm)")
    ax.set_ylabel("Cost / minimum cost")
    ax.set_title(f"(a) Cost, L = {L[k1]:.2f} and {L[k2]:.2f}")

    ax = axs[1]
    z = P["z"]
    ax.plot([150, 400], [150, 400], color=ps.INK, lw=0.7)
    for n, off, mk in (("gaussian", 1.8, "o"), ("softdisk", -1.8, "s")):
        est = (1000.0 / P[n]).mean(axis=2)                     # (pair, distance), mean of the 18 patches
        ax.errorbar(z + off, est.mean(axis=0), yerr=est.std(axis=0), fmt=mk, ms=2.8, color=ps.MODEL_COLOR[n],
                    elinewidth=0.8, capsize=1.5, label=name_of[n])
    ax.set_xlim(207, 300)
    ax.set_ylim(195, 395)
    ax.set_xticks([220, 260, 300])
    ax.set_yticks([200, 250, 300, 350])
    ax.set_xlabel("True distance (mm)")
    ax.set_ylabel("Estimated distance (mm)")
    ax.set_title("(b) All 105 pairs")
    ax.legend(loc="upper left", fontsize=5.4, handlelength=1.0, borderaxespad=0.2)

    ax = axs[2]
    rng = np.random.default_rng(1)
    for n, y in (("gaussian", 1.0), ("softdisk", 0.0)):
        v = 100 * np.sqrt(np.mean(((1000.0 / P[n] - z[None, :, None]) / z[None, :, None]) ** 2, axis=(1, 2)))
        ax.plot(v, y + rng.uniform(-0.17, 0.17, len(v)), "o", ms=1.8, color=ps.MODEL_COLOR[n], alpha=0.55, mew=0)
        ax.plot([v.mean()] * 2, [y - 0.26, y + 0.26], color=ps.INK, lw=1.0)
        ax.annotate(f"mean {v.mean():.1f}%", (v.mean(), y + 0.27), xytext=(0, 0.5), textcoords="offset points",
                    ha="center", va="bottom", fontsize=5.6, color=ps.INK2)
    ax.set_yticks([0, 1], ["Soft disk", "Gaussian"])
    ax.set_ylim(-0.45, 1.65)
    ax.set_xlim(0, 58)
    ax.set_xticks([0, 10, 20, 40])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Relative RMS error of a pair (%)")
    ax.set_title("(c) Error of each pair")

    ax = axs[3]
    groups = [("gaussian", "wiener"), ("gaussian", "admm"), ("softdisk", "wiener"), ("softdisk", "admm")]
    x = np.arange(len(groups))
    pairs = [f"{a}-{b}" for a, b in E.PAIRS]
    for xi, (n, sv) in zip(x, groups):
        known = B["gain_db"][f"{sv} {n} z from known"]
        est = [B["gain_db"][f"{sv} {n} z from {p}"] for p in pairs]
        ax.bar(xi, known, 0.62, color=ps.MODEL_COLOR[n], alpha=0.45 if sv == "wiener" else 1.0)
        ax.plot(np.full(len(est), xi) + np.linspace(-0.18, 0.18, len(est)), est, "o", ms=2.6, mfc=WHITE,
                mec=ps.INK, mew=0.7)
    ax.set_xticks(x, ["Gauss.\nWiener", "Gauss.\nADMM", "Soft\nWiener", "Soft\nADMM"], fontsize=5.8)
    ax.set_ylim(0, 2.75)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("PSNR gain, real (dB)")
    ax.set_title("(d) Deblurring with estimated z")
    handles = [plt.Rectangle((0, 0), 1, 1, fc=ps.MUTED, ec="none"),
               plt.Line2D([], [], marker="o", ls="", ms=2.6, mfc=WHITE, mec=ps.INK, mew=0.7)]
    ax.legend(handles, ["True z", "z from two captures"], loc="upper left", fontsize=5.4, handlelength=1.0,
              borderaxespad=0.2)
    save(fig, "e5")


FIGS = {"overview": fig_overview, "e1": fig_e1, "e2": fig_e2, "e3": fig_e3, "e4": fig_e4,
        "e4_examples": fig_e4_examples, "e5": fig_e5}


def main():
    global OUT, PNG
    args = sys.argv[1:]
    if "--out" in args:
        i = args.index("--out")
        OUT = Path(args[i + 1]).resolve()
        del args[i:i + 2]
    if "--pdf-only" in args:
        PNG = False
        args.remove("--pdf-only")
    unknown = [a for a in args if a not in FIGS]
    if unknown:
        sys.exit(f"unknown figure(s) {unknown}; choose from {list(FIGS)}")
    style()
    for name in (args or FIGS):
        try:
            FIGS[name]()
        except FileNotFoundError as e:       # overview and e5 read the cached captures
            plt.close("all")
            print(f"skipped {name}: {e.filename} not found (download the raw captures and build the cache first)")


if __name__ == "__main__":
    main()

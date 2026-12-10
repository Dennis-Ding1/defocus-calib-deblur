"""Extension: depth from defocus with the calibrated blur model.

Two captures of the same scene at different lens positions are explained by
one object distance: the distance z whose predicted PSF pair (k1, k2) makes
I1 * k2 and I2 * k1 agree. The cost is the least-squares residual left after
eliminating the unknown sharp image,

    E(z) = sum_q |F1 K2 - g F2 K1|^2 / (K1^2 + K2^2 + eps),

with the gain g between the two captures solved in closed form per patch. The
captures are filtered first and cut into windowed patches afterwards: blurring
mixes pixels across patch borders, so a windowed patch no longer obeys
I1 * k2 = I2 * k1 and its cost minimum is shifted even for an exact model.

Everything the estimator needs comes from six dot-grid captures at two
distances (19.9 and 29.8 cm): the lens model, and the focus-breathing scale
that registers the two captures. The five distances in between are never
seen in calibration and their true values are known, so the depth error is
measured directly.

Two numbers are reported per lens pair: the raw error, and the error after a
one-point correction, in which the patches of one distance (t7) supply a
constant dioptre offset that is removed from the other four distances. The
report uses only the raw estimates, for all 105 pairs of lens positions
(e5_all_pairs.py, which imports this module); this script runs the four pairs
that E6 also uses and stores the calibration (breathing constant, models).

Outputs results/e5_dfd.json and results/figures/e5_depth_from_defocus.png
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from blurcal import align
from blurcal import config as C
from blurcal import plotstyle as ps
from blurcal import psfmodel
from blurcal.deconv import DEVICE
from blurcal.dots import field_position
from blurcal.psfs import PSFBank
from blurcal.rawio import load_normalized

import matplotlib.pyplot as plt

CAL_FOLDERS = ("t10", "t4")
TEST_FOLDERS = ["t9", "t8", "t7", "t6", "t5"]
REF_FOLDER = "t7"                           # supplies the one-point offset
PATTERNS = ["train-20", "train-50"]
PAIRS = [(4, 12), (6, 11), (2, 14), (0, 8)]
PATCH = 192
GRID = 3                                    # GRID x GRID patches around the frame centre
DPT = np.arange(2.6, 6.2001, 0.01)         # candidate object dioptres (16 to 38 cm)
EPS = 1e-3
CROP = 1024                                 # central region that is filtered before the patches are cut from it
TAPER = 48                                  # px, smooth fall-off at the border of that region
Q_STEP = 1.0 / 4096                         # step of the radial frequency table, cycles per pixel


def breathing(folders):
    """Focus-breathing law from dot grids: ln(magnification) = -beta * L, about centre c0."""
    L = C.LENS_POSITIONS
    logs, dL, ts, ss = [], [], [], []
    for name in folders:
        cen = np.load(C.PROC_DIR / f"dots_{name}.npz")["centres"]
        ref = 7
        src = cen[ref].reshape(-1, 2).copy()
        src[field_position(src) > 0.45] = np.nan
        for k in range(C.N_LENS):
            if k == ref:
                continue
            s, t, _, _ = align.similarity_from_points(src, cen[k].reshape(-1, 2))
            logs.append(np.log(s))
            dL.append(L[k] - L[ref])
            ts.append(t)
            ss.append(s)
    logs, dL, ts, ss = np.array(logs), np.array(dL), np.array(ts), np.array(ss)
    beta = -(dL * logs).sum() / (dL * dL).sum()
    c0 = ((1 - ss)[:, None] * ts).sum(axis=0) / ((1 - ss) ** 2).sum()
    resid = np.sqrt(np.mean((logs + beta * dL) ** 2))
    return float(beta), c0, float(resid)


def transfer_stacks(model, L1, L2, scale):
    """Model transfer functions of both captures for every candidate depth, tabulated against radial frequency."""
    q = np.arange(0.0, 0.708 + 2 * Q_STEP, Q_STEP)          # up to the corner of the frequency plane
    mtf = psfmodel.MODELS[model.kind][0]
    K1 = np.stack([mtf(q, *model.psf_params(1000.0 / d, L1)) for d in DPT]).astype(np.float32)
    # capture 2 is resampled by `scale` into the geometry of capture 1, which stretches its PSF
    K2 = np.stack([mtf(q * scale, *model.psf_params(1000.0 / d, L2)) for d in DPT]).astype(np.float32)
    return K1, K2


def estimate(stacks, I1, I2):
    """Per-patch object dioptre and normalised cost curves."""
    K1, K2 = (torch.as_tensor(K, device=DEVICE) for K in stacks)
    ramp = 0.5 - 0.5 * np.cos(np.pi * (np.arange(TAPER) + 0.5) / TAPER)
    edge = np.concatenate([ramp, np.ones(CROP - 2 * TAPER), ramp])
    taper = torch.as_tensor(np.outer(edge, edge), dtype=torch.float32, device=DEVICE)
    win = torch.as_tensor(np.outer(np.hanning(PATCH), np.hanning(PATCH)), dtype=torch.float32, device=DEVICE)
    y0, x0 = C.H // 2 - CROP // 2, C.W // 2 - CROP // 2
    F1, F2 = [], []
    for I, out in ((I1, F1), (I2, F2)):
        c = torch.as_tensor(np.ascontiguousarray(I[y0:y0 + CROP, x0:x0 + CROP]), dtype=torch.float32, device=DEVICE)
        out.append(torch.fft.rfft2(taper * (c - c.mean())))
    F1, F2 = F1[0], F2[0]
    # linear interpolation of the transfer function tables onto the 2-D frequency grid
    pos = np.hypot(np.fft.fftfreq(CROP)[:, None], np.fft.rfftfreq(CROP)[None, :]) / Q_STEP
    i0 = torch.as_tensor(np.floor(pos).astype(np.int64), device=DEVICE)
    fr = torch.as_tensor((pos - np.floor(pos)).astype(np.float32), device=DEVICE)
    m0, m1 = CROP // 2 - PATCH * GRID // 2, CROP // 2 + PATCH * GRID // 2

    def patches(x):
        return x[m0:m1, m0:m1].reshape(GRID, PATCH, GRID, PATCH).permute(0, 2, 1, 3).reshape(-1, PATCH, PATCH) * win

    costs = []
    for k1, k2 in zip(K1, K2):
        k1 = k1[i0] * (1 - fr) + k1[i0 + 1] * fr
        k2 = k2[i0] * (1 - fr) + k2[i0 + 1] * fr
        den = torch.sqrt(k1 ** 2 + k2 ** 2 + EPS)
        a = patches(torch.fft.irfft2(F1 * (k2 / den), s=(CROP, CROP)))    # the common blurred image predicted from capture 1
        b = patches(torch.fft.irfft2(F2 * (k1 / den), s=(CROP, CROP)))    # ... and from capture 2
        g = (a * b).sum(dim=(1, 2)) / (b * b).sum(dim=(1, 2))
        costs.append(((a - g[:, None, None] * b) ** 2).sum(dim=(1, 2)))
    costs = torch.stack(costs).double().cpu().numpy()                     # (candidate, patch)
    out, curves = [], []
    for cost in costs.T:
        k = int(np.argmin(cost))
        d = DPT[k]
        if 0 < k < len(DPT) - 1:              # parabolic refinement of the minimum
            c_m, c_0, c_p = cost[k - 1], cost[k], cost[k + 1]
            d += 0.5 * (c_m - c_p) / (c_m - 2 * c_0 + c_p) * (DPT[1] - DPT[0])
        out.append(d)
        curves.append(cost / cost.min())
    return np.array(out), np.array(curves)


def error_stats(z_est, z_true):
    e = z_est - z_true
    return {"rmse_mm": float(np.sqrt(np.mean(e ** 2))), "median_abs_mm": float(np.median(np.abs(e))),
            "rel_rmse_percent": float(100 * np.sqrt(np.mean((e / z_true) ** 2))),
            "bias_mm": float(e.mean()),
            "rmse_dioptres": float(np.sqrt(np.mean((1000 / z_est - 1000 / z_true) ** 2)))}


def main():
    ps.apply()
    bank = PSFBank()
    cal = bank.calibration_set(folders=CAL_FOLDERS)
    models = {"softdisk": bank.calibrate("softdisk", cal), "gaussian": bank.calibrate("gaussian", cal)}
    beta, c0, bres = breathing(CAL_FOLDERS)
    print(f"breathing: ln m = -{beta:.4f} L about ({c0[0]:.1f}, {c0[1]:.1f}); fit residual {bres:.1e}")
    L = C.LENS_POSITIONS
    n_p = GRID * GRID * len(PATTERNS)
    z_true = np.array([bank.z_mm[C.DISTANCES.index(n)] for n in TEST_FOLDERS])

    dpt_est = {n: {} for n in models}          # [model][pair] -> (distance, patch) dioptres
    curves_example = None
    for (k1, k2) in PAIRS:
        scale = float(np.exp(-beta * (L[k1] - L[k2])))       # magnification of capture 1 relative to capture 2
        t = c0 * (1.0 - scale)
        stacks = {n: transfer_stacks(m, L[k1], L[k2], scale) for n, m in models.items()}
        est = {n: [] for n in models}
        for name in TEST_FOLDERS:
            row = {n: [] for n in models}
            for pat in PATTERNS:
                I1 = load_normalized(name, pat, k1)
                I2 = align.warp_to(load_normalized(name, pat, k2), scale, t, (C.H, C.W))
                for n in models:
                    d, curves = estimate(stacks[n], I1, I2)
                    row[n].append(d)
                    if n == "softdisk" and (k1, k2) == PAIRS[0] and name == REF_FOLDER and pat == PATTERNS[0]:
                        curves_example = curves
            for n in models:
                est[n].append(np.concatenate(row[n]))
        for n in models:
            dpt_est[n][(k1, k2)] = np.array(est[n])
        print(f"pair {k1}-{k2} done", flush=True)

    ref_i = TEST_FOLDERS.index(REF_FOLDER)
    others = [i for i in range(len(TEST_FOLDERS)) if i != ref_i]
    summary = {"calibration": {"folders": list(CAL_FOLDERS), "lens_idx": [0, 5, 14], "breathing_beta": beta,
                               "breathing_centre": c0.tolist(), "models": {n: m.to_dict() for n, m in models.items()}},
               "patch_px": PATCH, "patches_per_distance": n_p, "test_folders": TEST_FOLDERS,
               "true_mm": z_true.tolist(), "one_point_reference": REF_FOLDER, "pairs": {}}
    for (k1, k2) in PAIRS:
        entry = {"lens_positions": [float(L[k1]), float(L[k2])]}
        for n in models:
            d = dpt_est[n][(k1, k2)]
            zt = np.repeat(z_true[:, None], n_p, axis=1)
            raw = error_stats(1000.0 / d.ravel(), zt.ravel())
            offset = float(np.mean(d[ref_i] - 1000.0 / z_true[ref_i]))            # dioptres
            corr = error_stats(1000.0 / (d[others] - offset).ravel(), zt[others].ravel())
            entry[n] = {"raw": raw, "one_point": corr, "offset_dioptres": offset,
                        "mean_mm": (1000.0 / d).mean(axis=1).tolist(), "std_mm": (1000.0 / d).std(axis=1).tolist(),
                        "mean_mm_one_point": (1000.0 / (d - offset)).mean(axis=1).tolist()}
        summary["pairs"][f"{k1}-{k2}"] = entry
    (C.RESULTS_DIR / "e5_dfd.json").write_text(json.dumps(summary, indent=1))

    print("\npair      soft disk: raw RMSE mm (rel %) | offset D | one-point RMSE mm (rel %)    Gaussian: raw | one-point")
    for key, e in summary["pairs"].items():
        s, g = e["softdisk"], e["gaussian"]
        print(f"  {key:6s}   {s['raw']['rmse_mm']:6.1f} ({s['raw']['rel_rmse_percent']:4.1f}%) | {s['offset_dioptres']:+.3f} |"
              f" {s['one_point']['rmse_mm']:6.1f} ({s['one_point']['rel_rmse_percent']:4.1f}%)"
              f"            {g['raw']['rmse_mm']:6.1f} | {g['one_point']['rmse_mm']:6.1f}")
    main_pair = f"{PAIRS[0][0]}-{PAIRS[0][1]}"
    e = summary["pairs"][main_pair]["softdisk"]
    print("true      ", np.round(z_true, 1))
    print("raw       ", np.round(e["mean_mm"], 1), "+-", np.round(e["std_mm"], 1))
    print("one-point ", np.round(e["mean_mm_one_point"], 1))

    # ---------------- figure ----------------
    fig, axs = plt.subplots(1, 3, figsize=(11.8, 3.8), constrained_layout=True)
    ax = axs[0]
    for cv in curves_example:
        ax.plot(1000.0 / DPT, cv, color=ps.BLUE, lw=0.8, alpha=0.7)
    ax.axvline(z_true[ref_i], color=ps.INK, lw=1.0, ls="--")
    ax.annotate("true distance", (z_true[ref_i], 0.97), xycoords=("data", "axes fraction"), xytext=(4, 0),
                textcoords="offset points", fontsize=8, color=ps.INK2, va="top")
    ax.set_xlim(200, 330)
    ax.set_ylim(0.9, 6)
    ax.set_xlabel("Candidate distance (mm)")
    ax.set_ylabel("Cost / minimum cost")
    ax.set_title(f"a  Cost curves of 9 patches ({z_true[ref_i] / 10:.1f} cm)")

    ax = axs[1]
    lo, hi = 195, 335
    ax.plot([lo, hi], [lo, hi], color=ps.INK, lw=1.0)
    k1, k2 = PAIRS[0]
    for n, off in (("gaussian", 1.8), ("softdisk", -1.8)):
        e = summary["pairs"][main_pair][n]
        ax.errorbar(z_true + off, e["mean_mm"], yerr=e["std_mm"], fmt="o", ms=5, color=ps.MODEL_COLOR[n],
                    elinewidth=1.2, capsize=2, label=f"{ps.MODEL_LABEL[n]}, raw")
    e = summary["pairs"][main_pair]["softdisk"]
    ax.plot(z_true, e["mean_mm_one_point"], "s", ms=5, mfc="none", mec=ps.BLUE, mew=1.3,
            label="Soft-edged disk, one-point offset removed")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_xlabel("True distance (mm)")
    ax.set_ylabel("Estimated distance (mm)")
    ax.set_title(f"b  Depth from two captures (L = {L[k1]:.2f}, {L[k2]:.2f})")
    ax.legend(loc="lower right", fontsize=7)

    ax = axs[2]
    labels = [f"{L[a]:.2f}, {L[b]:.2f}" for a, b in PAIRS]
    x = np.arange(len(PAIRS))
    wbar = 0.36
    for key, off, col, lab in (("raw", -wbar / 2 - 0.01, ps.BLUE, "Raw"),
                               ("one_point", wbar / 2 + 0.01, "#86b6ef", "One-point offset removed")):
        vals = [summary["pairs"][f"{a}-{b}"]["softdisk"][key]["rmse_mm"] for a, b in PAIRS]
        ax.bar(x + off, vals, wbar, color=col, label=lab)
        for xi, v in zip(x + off, vals):
            ax.annotate(f"{v:.1f}", (xi, v), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=7, color=ps.INK2)
    ax.set_xticks(x, labels)
    ax.set_xlabel("Lens positions of the two captures")
    ax.set_ylabel("Depth RMSE, soft-edged disk (mm)")
    ax.set_title("c  Error by capture pair")
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, 19)
    ax.legend(loc="upper left")
    ps.save(fig, C.FIG_DIR / "e5_depth_from_defocus.png")


if __name__ == "__main__":
    main()

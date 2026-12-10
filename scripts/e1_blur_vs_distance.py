"""E1: how does blur change with distance and focus?

Tests the thin-lens prediction that the defocus disk radius depends on object
distance z and lens position L only through the defocus
    D = 1/z - (a + b L),   r = A(L) |D|,   A(L) = A / (1 - f (a + b L)),
where A(L) is the thin-lens blur scale f v / (2 N p) with v changing with focus.

Outputs results/e1.json, results/model_full.json and results/figures/e1_blur_vs_distance.png
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from blurcal import config as C
from blurcal import dataset, plotstyle as ps
from blurcal.fit import fit_radius_tied
from blurcal.lensmodel import LensModel, fit_free_dioptres, fit_model, predict_profile

import matplotlib.pyplot as plt


def main():
    ps.apply()
    Z = dataset.load_zones()
    z_mm, L = Z["z_mm"], C.LENS_POSITIONS
    caps = dataset.captures(Z, "centre")
    order = np.argsort(z_mm)                      # nearest distance first
    colour = {d: ps.DISTANCE_RAMP[i] for i, d in enumerate(order)}

    # --- global thin-lens fit on every centre-zone profile ---------------------------------
    init = LensModel(A=2.0, a=11.0, b=-14.0, s0=0.8, c=0.1, kt=0.8)
    model, cost = fit_model(caps, "softdisk", ("A", "a", "b", "s0", "c", "kt"), init)
    rms_global = np.array([predict_profile(model, c)[1] for c in caps])
    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (C.RESULTS_DIR / "model_full.json").write_text(json.dumps(model.to_dict(), indent=1))

    # --- the same model with every folder's distance left free -----------------------------
    group = [c.tag[0] for c in caps]
    model_free, dpt_blur, cost_free = fit_free_dioptres(caps, group, model, free=("A", "s0", "c", "kt"))
    dpt_ruler = 1000.0 / z_mm
    # a, b are degenerate with a common shift/scale of the free dioptres, so compare after
    # the best linear map (this is exactly refitting a and b to the 7 points).
    slope, icpt = np.polyfit(dpt_blur, dpt_ruler, 1)
    dpt_blur_cal = icpt + slope * dpt_blur
    dpt_resid = dpt_blur_cal - dpt_ruler
    z_blur = 1000.0 / dpt_blur_cal
    rms_free = np.sqrt(np.mean(dpt_resid ** 2))

    # --- per-capture disk radius under the global edge law ---------------------------------
    r_meas = np.full((7, 15), np.nan)
    for c in caps:
        s_of_r = lambda r, t=model.kt * c.pm: max(np.sqrt(model.s0 ** 2 + (model.c * r) ** 2 + t ** 2), 0.3)
        r_meas[c.tag] = fit_radius_tied(c.y, c.w, c.R, s_of_r)[0]
    D = dpt_ruler[:, None] - (model.a + model.b * L[None, :])       # signed defocus, dioptres
    AL = model.scale(L)                                              # blur scale at every lens position
    r_pred = AL[None, :] * np.abs(D)
    r_norm = r_meas * (model.A / AL)[None, :]                        # radius scaled to focus at infinity
    resid = r_meas - r_pred

    # spread between the 7 curves at equal defocus: interpolate each curve onto a common grid
    grid = np.linspace(max(D.min(axis=1)), min(D.max(axis=1)), 60)
    curves = np.array([np.interp(grid, D[d], r_norm[d]) for d in range(7)])   # D increases with L (b < 0)
    spread = curves.std(axis=0)
    # the same spread if the curves are compared at equal lens position instead
    spread_L = r_meas.std(axis=0)

    L_star = (dpt_ruler - model.a) / model.b
    summary = {
        "model": model.to_dict(),
        "nominal_A_px_per_dioptre": C.NOMINAL_A0,
        "A_of_L": AL.tolist(),
        "profile_rms_percent": {"median": float(np.median(rms_global) * 100), "mean": float(rms_global.mean() * 100)},
        "radius_residual_px": {"rms_normalised": float(np.sqrt(np.nanmean((r_norm - model.A * np.abs(D)) ** 2))), "rms": float(np.sqrt(np.nanmean(resid ** 2))), "max_abs": float(np.nanmax(np.abs(resid))),
                               "rms_object_nearer_than_focus": float(np.sqrt(np.mean(resid[D > 0] ** 2))),
                               "rms_object_farther_than_focus": float(np.sqrt(np.mean(resid[D < 0] ** 2)))},
        "spread_between_distances_px": {"at_equal_defocus_mean": float(spread.mean()), "at_equal_defocus_max": float(spread.max()),
                                        "at_equal_lens_position_mean": float(spread_L.mean()),
                                        "at_equal_lens_position_max": float(spread_L.max())},
        "radius_range_px": [float(np.nanmin(r_meas)), float(np.nanmax(r_meas))],
        "defocus_range_dioptres": [float(D.min()), float(D.max())],
        "focus_map_test": {"distance_folders": C.DISTANCES, "z_ruler_mm": z_mm.tolist(), "z_from_blur_mm": z_blur.tolist(),
                           "dioptre_residual": dpt_resid.tolist(), "rms_dioptre": float(rms_free),
                           "rms_mm": float(np.sqrt(np.mean((z_blur - z_mm) ** 2))),
                           "best_focus_lens_position": L_star.tolist(),
                           "profile_cost_thin_lens": cost, "profile_cost_free_distances": cost_free},
    }
    (C.RESULTS_DIR / "e1.json").write_text(json.dumps(summary, indent=1))
    np.savez(C.PROC_DIR / "e1_radius.npz", r_meas=r_meas, defocus=D, r_pred=r_pred,
             r_norm=r_norm, A_of_L=AL)

    # --- figure ---------------------------------------------------------------------------
    fig, axs = plt.subplots(2, 2, figsize=(9.6, 7.2), constrained_layout=True)
    ax = axs[0, 0]
    for d in order:
        ax.plot(L, r_meas[d], "-o", color=colour[d], ms=3.5, lw=1.4)
    ax.set_xlabel("iOS lens position L")
    ax.set_ylabel("Defocus disk radius r (px)")
    ax.set_title("a  Against lens position: seven shifted curves")
    ax.set_ylim(0, None)

    ax = axs[0, 1]
    dd = np.linspace(D.min(), D.max(), 200)
    ax.plot(dd, model.A * np.abs(dd), color=ps.INK, lw=1.2, label=f"slope A = {model.A:.2f} px per dioptre", zorder=1)
    for d in order:
        ax.plot(D[d], r_norm[d], "o", color=colour[d], ms=3.5, zorder=2)
    ax.set_xlabel("Defocus D = 1/z − 1/z_f(L)  (dioptres)")
    ax.set_ylabel("Disk radius r · A / A(L) (px)")
    ax.set_title("b  Against defocus: one curve")
    ax.set_ylim(0, None)
    ax.legend(loc="upper center")

    ax = axs[1, 0]
    ax.axhline(0, color=ps.AXIS, lw=0.8)
    for d in order:
        ax.plot(D[d], resid[d], "-o", color=colour[d], ms=3, lw=1.0)
    ax.set_xlabel("Defocus D (dioptres)")
    ax.set_ylabel("Measured − predicted radius (px)")
    ax.set_title(f"c  Residual from the thin-lens line (RMS {summary['radius_residual_px']['rms']:.2f} px)")
    lim = 1.15 * np.nanmax(np.abs(resid))
    ax.set_ylim(-lim, lim)

    ax = axs[1, 1]
    lo, hi = z_mm.min() - 8, z_mm.max() + 8
    ax.plot([lo, hi], [lo, hi], color=ps.INK, lw=1.0, label="equal")
    for d in order:
        ax.plot(z_mm[d], z_blur[d], "o", color=colour[d], ms=7, mec=ps.SURFACE, mew=1.0)
    ax.set_xlabel("Distance from monitor pixel grid (mm)")
    ax.set_ylabel("Distance from defocus blur (mm)")
    ax.set_title(f"d  Focus map check (RMS {summary['focus_map_test']['rms_mm']:.1f} mm)")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")

    handles = [plt.Line2D([], [], marker="o", ls="", color=colour[d], label=f"{z_mm[d] / 10:.1f} cm") for d in order]
    fig.legend(handles=handles, title="Object distance", loc="outside right center", fontsize=8, title_fontsize=8)
    ps.save(fig, C.FIG_DIR / "e1_blur_vs_distance.png")

    print(json.dumps({k: summary[k] for k in ("model", "nominal_A_px_per_dioptre", "profile_rms_percent",
                                             "radius_residual_px", "spread_between_distances_px")}, indent=1))
    print("focus map test: z ruler", np.round(z_mm, 1), "\n                z blur ", np.round(z_blur, 1),
          f"\n                rms {summary['focus_map_test']['rms_mm']:.2f} mm, {rms_free:.4f} D;"
          f" profile cost thin-lens {cost:.5f} vs free distances {cost_free:.5f}")


if __name__ == "__main__":
    main()

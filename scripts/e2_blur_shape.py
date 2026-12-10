"""E2: what shape is the blur?

Each capture's dot edge profile is fitted on its own with a Gaussian PSF and a
soft-edged disk PSF, and compared with the non-parametric measured PSF.
Reports the fit error against defocus at the frame centre and edge, how the
soft edge behaves on the two sides of focus, and how the PSF changes off-axis.

Outputs results/e2.json and results/figures/e2_blur_shape.png, e2_field.png
"""
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from blurcal import config as C
from blurcal import dataset, plotstyle as ps
from blurcal.fit import RHO, fit_profile, fit_radius_tied, model_profile
from blurcal.lensmodel import LensModel, fit_model, predict_profile
from blurcal.nonparam import RadialPSF, psf_distance
from blurcal.zones import ZONE_NAMES

import matplotlib.pyplot as plt


def main():
    ps.apply()
    Z = dataset.load_zones()
    z_mm, L = Z["z_mm"], C.LENS_POSITIONS
    model = LensModel(**json.loads((C.RESULTS_DIR / "model_full.json").read_text()))
    D = 1000.0 / z_mm[:, None] - (model.a + model.b * L[None, :])     # signed defocus (dioptres)
    est = RadialPSF()
    nodes = est.nodes

    # ---- PSF-space error of each per-capture fit against the measured (non-parametric) PSF
    psf_err = {m: np.full((7, 15, 3), np.nan) for m in ("gaussian", "softdisk")}
    for d in range(7):
        for k in range(15):
            for zi in range(3):
                h = Z["np_h"][d, k, zi, 0]
                if not np.isfinite(h).all():
                    continue
                hg = est.model_values("gaussian", (Z["gauss_sigma"][d, k, zi, 0],))
                hd = est.model_values("softdisk", (Z["disk_r"][d, k, zi, 0], Z["disk_s"][d, k, zi, 0]))
                psf_err["gaussian"][d, k, zi] = psf_distance(hg, h, nodes)
                psf_err["softdisk"][d, k, zi] = psf_distance(hd, h, nodes)

    g_rms, d_rms, n_rms = (Z[key][:, :, :, 0] * 100 for key in ("gauss_rms", "disk_rms", "np_rms"))
    absD = np.abs(D)
    blurred = absD > 1.5       # captures with a clearly resolved defocus disk (r > 3 px)

    def stats(a, mask):
        v = a[mask]
        return {"median": float(np.nanmedian(v)), "mean": float(np.nanmean(v)), "max": float(np.nanmax(v))}

    summary = {"profile_rms_percent": {}, "psf_rel_l2": {}}
    for zi, zone in enumerate(ZONE_NAMES):
        summary["profile_rms_percent"][zone] = {
            "gaussian_all": stats(g_rms[:, :, zi], np.ones_like(blurred)),
            "softdisk_all": stats(d_rms[:, :, zi], np.ones_like(blurred)),
            "nonparametric_all": stats(n_rms[:, :, zi], np.ones_like(blurred)),
            "gaussian_defocused": stats(g_rms[:, :, zi], blurred),
            "softdisk_defocused": stats(d_rms[:, :, zi], blurred),
            "ratio_gaussian_over_softdisk_defocused": float(np.nanmedian((g_rms / d_rms)[:, :, zi][blurred])),
            "softdisk_better_fraction_defocused": float(np.nanmean((d_rms < g_rms)[:, :, zi][blurred])),
        }
        summary["psf_rel_l2"][zone] = {
            "gaussian_defocused": stats(psf_err["gaussian"][:, :, zi], blurred),
            "softdisk_defocused": stats(psf_err["softdisk"][:, :, zi], blurred),
        }

    # ---- soft edge against signed defocus (centre zone, where r and s are separable)
    r_c, s_c = Z["disk_r"][:, :, 0, 0], Z["disk_s"][:, :, 0, 0]
    sep = r_c > 3.5
    pm = dataset.monitor_pixel_px()[:, None] * np.ones((1, 15))
    s_lens = np.sqrt(np.clip(s_c ** 2 - (model.kt * pm) ** 2, 0, None))      # target softness removed
    neg, pos = sep & (D < 0), sep & (D > 0)
    slope = {}
    for name, m in (("focused_nearer_than_object", neg), ("focused_farther_than_object", pos)):
        cfit = np.polyfit(r_c[m], s_lens[m], 1)
        slope[name] = {"s_at_r0_px": float(cfit[1]), "ds_dr": float(cfit[0]), "s_over_r_median": float(np.median(s_lens[m] / r_c[m]))}
    summary["soft_edge_lens_only"] = slope

    # ---- off-axis: focus shift of the radial and tangential blur extents in each zone.
    # Refit only the focus offset `a` for every (zone, selection), everything else fixed.
    shift = np.zeros((3, 3))
    rho_zone = np.zeros(3)
    r_sector = np.full((3, 3, 7, 15), np.nan)
    for zi, zone in enumerate(ZONE_NAMES):
        for si, sel in enumerate(dataset.SELECTIONS):
            caps = dataset.captures(Z, zone, sel)
            m, _ = fit_model(caps, "softdisk", ("a",), model)
            shift[zi, si] = m.a - model.a                      # dioptres; > 0 = focuses nearer
            rho_zone[zi] = np.mean([c.rho for c in caps])
            for c in caps:
                s_of_r = lambda r, t=model.kt * c.pm: max(np.sqrt(model.s0 ** 2 + (model.c * r) ** 2 + t ** 2), 0.3)
                r_sector[zi, si][c.tag] = fit_radius_tied(c.y, c.w, c.R, s_of_r)[0]
    rel = shift - shift[0]

    # How well does the centre model predict the other zones, and do field terms help?
    #   none:        centre model used everywhere
    #   scale:       blur radius scaled by (1 + kf rho^2), the field term of the proposal
    #   focus shift: one focus offset per zone
    zone_caps = {zone: dataset.captures(Z, zone, "full") for zone in ZONE_NAMES}
    all_caps = [c for zone in ZONE_NAMES for c in zone_caps[zone]]
    m_scale, _ = fit_model(all_caps, "softdisk", ("kf",), model)
    field_rms = {"none": {}, "scale": {}, "focus_shift": {}}
    for zi, zone in enumerate(ZONE_NAMES):
        m_shift = replace(model, a=model.a + shift[zi, 0])
        for name, m in (("none", model), ("scale", m_scale), ("focus_shift", m_shift)):
            field_rms[name][zone] = float(np.median([predict_profile(m, c)[1] for c in zone_caps[zone]]) * 100)
    r_far = r_sector[:, 0, :, 0]            # full-azimuth radius at lens position 0, all distances
    summary["field"] = {
        "zone_field_radius": rho_zone.tolist(),
        "focus_shift_dioptres": {zone: {sel: float(shift[zi, si]) for si, sel in enumerate(dataset.SELECTIONS)}
                                 for zi, zone in enumerate(ZONE_NAMES)},
        "tangential_minus_radial_dioptres": {zone: float(shift[zi, 2] - shift[zi, 1]) for zi, zone in enumerate(ZONE_NAMES)},
        "max_abs_focus_shift_dioptres": float(np.abs(rel).max()),
        "max_abs_focus_shift_as_radius_px": float(np.abs(rel).max() * model.A),
        "scale_term_kf": float(m_scale.kf),
        "radius_ratio_to_centre_at_L0": {zone: float(np.median(r_far[zi] / r_far[0])) for zi, zone in enumerate(ZONE_NAMES)},
        "profile_rms_percent_by_field_model": field_rms,
    }
    (C.RESULTS_DIR / "e2.json").write_text(json.dumps(summary, indent=1))
    np.savez(C.PROC_DIR / "e2_field.npz", shift=shift, rho_zone=rho_zone, r_sector=r_sector)

    # ================= figure 1: blur shape at the centre ==================================
    fig, axs = plt.subplots(2, 3, figsize=(11.5, 6.6), constrained_layout=True)
    d0 = 3                                    # distance folder t7
    examples = [(0, "far from focus"), (5, "moderate defocus")]
    for col, (k, label) in enumerate(examples):
        y, R = Z["profile"][d0, k, 0, 0], Z["R"][d0, k, 0, 0]
        g = fit_profile(y, Z["weight"][d0, k, 0, 0], R, "gaussian", fit_R=True)
        sd = fit_profile(y, Z["weight"][d0, k, 0, 0], R, "softdisk", fit_R=True)
        if col == 0:
            ax = axs[0, 0]
            ax.plot(RHO, y, ".", color=ps.INK, ms=3, label="Measured edge of a dot")
            ax.plot(RHO, model_profile(g["R"], "gaussian", g["params"], g["a"], g["b"]), color=ps.ORANGE, lw=1.6, label="Gaussian fit")
            ax.plot(RHO, model_profile(sd["R"], "softdisk", sd["params"], sd["a"], sd["b"]), color=ps.BLUE, lw=1.6, label="Soft-edged disk fit")
            ax.set_xlim(R - 26, R + 26)
            ax.set_xlabel("Distance from dot centre (px)")
            ax.set_ylabel("Normalised intensity")
            ax.set_title(f"a  Dot edge, defocus {D[d0, k]:+.1f} dioptres")
            ax.legend(loc="upper right")
            ax = axs[1, 0]
            ax.axhline(0, color=ps.AXIS, lw=0.8)
            ax.plot(RHO, 100 * (y - model_profile(g["R"], "gaussian", g["params"], g["a"], g["b"])), color=ps.ORANGE, lw=1.2,
                    label=f"Gaussian (RMS {100 * g['rms']:.2f}%)")
            ax.plot(RHO, 100 * (y - model_profile(sd["R"], "softdisk", sd["params"], sd["a"], sd["b"])), color=ps.BLUE, lw=1.2,
                    label=f"Soft-edged disk (RMS {100 * sd['rms']:.2f}%)")
            ax.set_xlim(R - 26, R + 26)
            ax.set_ylim(-3, 3)
            ax.set_xlabel("Distance from dot centre (px)")
            ax.set_ylabel("Data − fit (% of contrast)")
            ax.set_title("d  Fit residuals of the same edge")
            ax.legend(loc="lower right")
    # c: PSF shapes at three defocus levels
    ax = axs[0, 1]
    for k, ls in ((0, "-"), (4, "-"), (13, "-")):
        h = Z["np_h"][d0, k, 0, 0]
        hd = est.model_values("softdisk", (Z["disk_r"][d0, k, 0, 0], Z["disk_s"][d0, k, 0, 0]))
        hg = est.model_values("gaussian", (Z["gauss_sigma"][d0, k, 0, 0],))
        scale = np.pi * Z["disk_r"][d0, k, 0, 0] ** 2          # height of an ideal disk = 1
        ax.plot(nodes, h * scale, color=ps.INK, lw=1.6, label="Measured" if k == 0 else None)
        ax.plot(nodes, hd * scale, color=ps.BLUE, lw=1.2, ls="--", label="Soft-edged disk" if k == 0 else None)
        ax.plot(nodes, hg * scale, color=ps.ORANGE, lw=1.2, ls=":", label="Gaussian" if k == 0 else None)
        ax.annotate(f"{D[d0, k]:+.1f} D", (Z["disk_r"][d0, k, 0, 0], 0.5), xytext=(4, 0), textcoords="offset points",
                    fontsize=8, color=ps.INK2)
    ax.set_xlim(0, 22)
    ax.set_xlabel("Radius in the PSF (px)")
    ax.set_ylabel("PSF height × πr²")
    ax.set_title("b  Measured PSF profiles are flat-topped")
    ax.legend(loc="upper right")

    # d: profile error against defocus, centre and edge
    ax = axs[0, 2]
    for zi, (mk, fill) in ((0, ("o", True)), (2, ("s", False))):
        for arr, col in ((g_rms, ps.ORANGE), (d_rms, ps.BLUE)):
            ax.plot(D.ravel(), arr[:, :, zi].ravel(), mk, ms=3.5, color=col, mfc=col if fill else "none", mew=0.9, alpha=0.85)
    ax.plot(D.ravel(), n_rms[:, :, 0].ravel(), ".", ms=3, color=ps.MUTED)
    ax.set_xlabel("Defocus D (dioptres)")
    ax.set_ylabel("Edge-profile fit error (% RMS)")
    ax.set_title("c  Fit error of each model")
    ax.set_ylim(0, None)
    hd_ = [plt.Line2D([], [], marker="o", ls="", color=ps.ORANGE, label="Gaussian, centre"),
           plt.Line2D([], [], marker="s", ls="", color=ps.ORANGE, mfc="none", label="Gaussian, edge"),
           plt.Line2D([], [], marker="o", ls="", color=ps.BLUE, label="Soft-edged disk, centre"),
           plt.Line2D([], [], marker="s", ls="", color=ps.BLUE, mfc="none", label="Soft-edged disk, edge"),
           plt.Line2D([], [], marker=".", ls="", color=ps.MUTED, label="Non-parametric, centre")]
    ax.legend(handles=hd_, loc="upper right", fontsize=7, ncol=1)

    # e: PSF-space error
    ax = axs[1, 1]
    for name in ("gaussian", "softdisk"):
        ax.plot(D.ravel(), psf_err[name][:, :, 0].ravel(), "o", ms=3.5, color=ps.MODEL_COLOR[name], label=ps.MODEL_LABEL[name])
    ax.set_xlabel("Defocus D (dioptres)")
    ax.set_ylabel("Relative L2 distance to measured PSF")
    ax.set_title("e  PSF error against the measured PSF")
    ax.set_ylim(0, None)
    ax.legend(loc="upper center")

    # f: soft edge of the lens against signed defocus
    ax = axs[1, 2]
    order = np.argsort(z_mm)
    for i, d in enumerate(order):
        m = sep[d]
        ax.plot(D[d][m], s_lens[d][m], "o", ms=3.5, color=ps.DISTANCE_RAMP[i])
    ax.set_xlabel("Defocus D (dioptres)")
    ax.set_ylabel("Soft-edge width s (px)")
    ax.set_title("f  The disk edge softens with defocus")
    ax.set_ylim(0, None)
    ax.annotate("near to far distance:\nlight to dark", (0.03, 0.06), xycoords="axes fraction", fontsize=7, color=ps.INK2)
    ps.save(fig, C.FIG_DIR / "e2_blur_shape.png")

    # ================= figure 2: off-axis behaviour =======================================
    fig, axs = plt.subplots(1, 3, figsize=(11.5, 3.5), constrained_layout=True)
    for col, zi in enumerate((0, 2)):
        ax = axs[col]
        ax.plot(L, r_sector[zi, 1, d0], "-o", ms=3.5, color=ps.BLUE, label="Radial extent")
        ax.plot(L, r_sector[zi, 2, d0], "-o", ms=3.5, color=ps.ORANGE, label="Tangential extent")
        ax.set_xlabel("iOS lens position L")
        ax.set_ylabel("Defocus disk radius (px)")
        ax.set_title(f"{'ab'[col]}  {ZONE_NAMES[zi].capitalize()} of frame, {z_mm[d0] / 10:.1f} cm")
        ax.set_ylim(0, None)
        ax.legend(loc="upper center")
    ax = axs[2]
    for si, col_ in ((1, ps.BLUE), (2, ps.ORANGE)):
        sel = dataset.SELECTIONS[si]
        ax.plot(rho_zone, rel[:, si], "-o", ms=6, lw=1.2, color=col_, label=f"{sel.capitalize()} extent")
    ax.axhline(0, color=ps.AXIS, lw=0.8)
    ax.set_xlabel("Field radius (0 = centre, 1 = corner)")
    ax.set_ylabel("Focus shift from centre (dioptres)")
    ax.set_title("c  Best focus shifts little across the frame")
    ax.set_ylim(-0.5, 0.5)
    ax.set_xlim(0, 0.8)
    ax.legend(loc="lower left")
    ps.save(fig, C.FIG_DIR / "e2_field.png")

    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

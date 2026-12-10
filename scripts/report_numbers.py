"""Print every number quoted in the report next to the value the report gives.

The experiment scripts store their results in results/*.json and *.npz; some
numbers in the report are summaries of those files (means over trials, counts,
bootstrap intervals of paired differences). This script recomputes each of
them from the saved outputs, section by section, so every number in the report
can be traced to code. It does not need the raw captures.

Two quantities are not stored by any experiment and are recomputed here:
  * E1 with a constant blur scale (f_mm = 0 in blurcal.lensmodel), the
    comparison model of Sec. 5.1 (one fit, about 30 s);
  * the run time of the six-capture calibration (Sec. 2 says minutes on a
    laptop CPU).

Each line shows the value computed here and the value as written in the
report. Lines marked "<>" differ after rounding; lines marked "~" are stated
only approximately in the report and are not compared.

Run after the experiments (scripts/run_all.py):
    python scripts/report_numbers.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from blurcal import align
from blurcal import config as C
from blurcal import dataset
from blurcal.dots import field_position
from blurcal.fit import RHO, fit_profile, fit_radius_tied, model_profile
from blurcal.lensmodel import LensModel, fit_model
from blurcal.psfs import PSFBank

RES, PROC = C.RESULTS_DIR, C.PROC_DIR
n_mismatch = 0


def load(name):
    return json.loads((RES / name).read_text())


def show(label, value, report, fmt="{:.2f}", approx=False):
    """Print one number. value may be a float (formatted with fmt) or a ready string."""
    global n_mismatch
    text = value if isinstance(value, str) else fmt.format(value)
    if approx:
        flag = "  ~"
    elif text == report:
        flag = ""
    else:
        flag = "  <>"
        n_mismatch += 1
    print(f"  {label:<62s} {text:>13s}   report: {report}{flag}")


def span(values, fmt="{:.2f}"):
    return f"{fmt.format(min(values))}-{fmt.format(max(values))}"


def section(title):
    print(f"\n{title}")


def main():
    Z = dataset.load_zones()
    geo = dataset.load_geometry()
    model = LensModel(**load("model_full.json"))                  # fitted to all 105 captures (E1)
    real, syn = load("e4_real.json"), load("e4_synthetic.json")
    six = LensModel(**real["models"]["softdisk"])                 # fitted to the six calibration captures
    L = C.LENS_POSITIONS
    z_mm = Z["z_mm"]

    # ------------------------------------------------------------------ Sec. 3-4
    section("Method and setup (Sec. 3-4)")
    show("nominal blur scale f^2/(2 N p) (px/dpt)", C.NOMINAL_A0, "1.97")
    airy = 1.22 * 550e-6 * C.F_NUMBER / C.PIXEL_MM
    show("Airy radius 1.22 lambda N at 550 nm (px)", airy, "0.4", fmt="{:.1f}")
    show("dot radius R, centre zone, median (px)", float(np.nanmedian(Z["R"][:, :, 0, 0])), "42", fmt="{:.0f}")
    show("dots in the central zone per capture, median", float(np.median(Z["n_dots"][:, :, 0, 0])), "16", fmt="{:.0f}")
    show("monitor pixel pitch in the image, p_mon (px)", span(dataset.monitor_pixel_px()), "0.94-1.42")
    zs = np.sort(z_mm)
    show("capture distances, nearest to farthest (cm)", span(zs / 10, "{:.1f}"), "19.9-29.8")
    show("steps between distances (mm)", ", ".join(f"{s:.0f}" for s in np.diff(zs)), "20, 20, 20, 20, 10, 9")
    v = 1.0 / (1.0 / C.FOCAL_MM - 1.0 / zs[0])            # image distance when focused at the nearest folder
    show("nearest distance measured from the sensor (cm)", (zs[0] + v) / 10, "20.3", fmt="{:.1f}")
    show("E4 test distances t5, t7, t9 (cm)",
         ", ".join(f"{z_mm[C.DISTANCES.index(n)] / 10:.1f}" for n in ("t9", "t7", "t5")), "21.9, 25.9, 28.9")
    show("E4 validation distance t6, direct-reuse distance t8 (cm)",
         ", ".join(f"{z_mm[C.DISTANCES.index(n)] / 10:.1f}" for n in ("t6", "t8")), "27.9, 23.9")

    # ------------------------------------------------------------------ Table 1
    section("Table 1: lens model parameters (105 captures / 6 captures)")
    for name, rep105, rep6 in (("A", "1.98", "1.93"), ("a", "11.54", "11.81"), ("b", "-13.99", "-14.53"),
                               ("s0", "0.29", "0.00"), ("c", "0.17", "0.16")):
        show(f"{name}, 105 captures", getattr(model, name), rep105)
        show(f"{name}, 6 captures", getattr(six, name), rep6)
    show("kappa (monitor edge softness), 105 captures", model.kt, "1.02")

    # ------------------------------------------------------------------ E1
    section("E1: blur size follows the thin lens law (Sec. 5.1)")
    e1 = load("e1.json")
    sp, rr = e1["spread_between_distances_px"], e1["radius_residual_px"]
    show("spread between distances at equal lens position (px)", sp["at_equal_lens_position_mean"], "1.1", fmt="{:.1f}")
    show("spread between distances at equal defocus (px)", sp["at_equal_defocus_mean"], "0.12")
    show("radius residual, RMS (px)", rr["rms"], "0.16")
    show("radius residual, largest (px)", rr["max_abs"], "0.74")
    show("disk radii, range (px)", span(e1["radius_range_px"], "{:.0f}"), "0-17")
    show("blur scale A (px/dpt)", model.A, "1.98")
    ci = load("ci.json")
    show("A, 95% interval, distances resampled", span(ci["e1"]["A_ci95"]), "1.87-2.14")
    show("focus map check: blur vs. pixel-grid distances, RMS (mm)", e1["focus_map_test"]["rms_mm"], "3.2", fmt="{:.1f}")

    # Comparison model: the same fit with a constant blur scale A (f_mm = 0).
    caps = dataset.captures(Z, "centre")
    init = LensModel(A=2.0, a=11.0, b=-14.0, s0=0.8, c=0.1, kt=0.8, f_mm=0.0)
    const, _ = fit_model(caps, "softdisk", ("A", "a", "b", "s0", "c", "kt"), init)
    r_const = np.full((7, 15), np.nan)
    for c in caps:
        s_of_r = lambda r, t=const.kt * c.pm: max(np.sqrt(const.s0 ** 2 + (const.c * r) ** 2 + t ** 2), 0.3)
        r_const[c.tag] = fit_radius_tied(c.y, c.w, c.R, s_of_r)[0]
    res_const = r_const - const.blur_radius(z_mm[:, None], L[None, :])
    r1 = np.load(PROC / "e1_radius.npz")
    res_AL = r1["r_meas"] - r1["r_pred"]
    show("constant A: radius residual, RMS (px)", float(np.sqrt(np.nanmean(res_const ** 2))), "0.21")
    show("constant A: mean residual at L = 0 (px)", f"{np.nanmean(res_const[:, 0]):+.2f}", "+0.45")
    show("   ... range over the seven distances (px)", span(res_const[:, 0]), "-", approx=True)
    show("A(L): mean residual at L = 0 (px)", f"{np.nanmean(res_AL[:, 0]):+.2f}", "+0.15")

    # ------------------------------------------------------------------ E2
    section("E2: the blur is a soft-edged disk (Sec. 5.2)")
    D = 1000.0 / z_mm[:, None] - (model.a + model.b * L[None, :])
    d0, k0 = 3, 0                                   # the example edge of Fig. 4a (t7, L = 0)
    y, R, w = Z["profile"][d0, k0, 0, 0], Z["R"][d0, k0, 0, 0], Z["weight"][d0, k0, 0, 0]
    g = fit_profile(y, w, R, "gaussian", fit_R=True)
    resid = 100 * (y - model_profile(g["R"], "gaussian", g["params"], g["a"], g["b"]))
    shown = (w > 0) & (np.abs(RHO - R) < 26)        # the range plotted in Fig. 4a
    show("example edge (Fig. 4a): defocus D (dpt)", D[d0, k0], "-7.7", fmt="{:.1f}")
    show("   ... Gaussian residual, largest / smallest (% of contrast)",
         f"{resid[shown].max():+.1f} / {resid[shown].min():+.1f}", "about +-2.5", approx=True)
    e2 = load("e2.json")
    pc, pl = e2["profile_rms_percent"]["centre"], e2["psf_rel_l2"]["centre"]
    show("defocused centre captures: median profile error, Gaussian (%)", pc["gaussian_defocused"]["median"], "0.60")
    show("defocused centre captures: median profile error, soft disk (%)", pc["softdisk_defocused"]["median"], "0.16")
    show("   ... soft disk fits better (% of captures)", 100 * pc["softdisk_better_fraction_defocused"], "97",
         fmt="{:.0f}")
    show("distance to the measured PSF, mean, Gaussian", pl["gaussian_defocused"]["mean"], "0.22")
    show("distance to the measured PSF, mean, soft disk", pl["softdisk_defocused"]["mean"], "0.06")
    se = e2["soft_edge_lens_only"]
    beyond, nearer = se["focused_nearer_than_object"], se["focused_farther_than_object"]
    show("edge width at r = 6 px, object beyond focus (px)", beyond["s_at_r0_px"] + 6 * beyond["ds_dr"], "1.5",
         fmt="{:.1f}")
    show("edge width at r = 6 px, object nearer than focus (px)", nearer["s_at_r0_px"] + 6 * nearer["ds_dr"], "1.05")
    fld = e2["field"]
    ratio = fld["radius_ratio_to_centre_at_L0"]
    show("disk radius in mid / edge zones vs. centre, largest change (%)",
         100 * max(abs(ratio[z] - 1) for z in ("mid", "edge")), "within 4", fmt="{:.1f}", approx=True)
    show("best-focus shift across the frame, largest (dpt)", fld["max_abs_focus_shift_dioptres"], "0.29")
    show("field term k_f", fld["scale_term_kf"], "-0.01")
    pr = e2["profile_rms_percent"]
    show("off-axis profile error, soft disk, mid / edge (%)",
         " / ".join(f"{pr[z]['softdisk_all']['median']:.2f}" for z in ("mid", "edge")), "0.28 / 0.31")
    show("off-axis profile error, measured PSF, mid / edge (%)",
         " / ".join(f"{pr[z]['nonparametric_all']['median']:.2f}" for z in ("mid", "edge")), "0.12 / 0.11")

    # ------------------------------------------------------------------ E3
    section("E3: calibration budget (Sec. 5.3, Table 2: mean / 90th pct. radius error, PSF distance)")
    e3 = load("e3.json")
    trials = {}
    for k, strat, t, err, A in load("e3_trials.json"):
        trials.setdefault((k, strat), {})[t] = (err, A)

    def row(key):
        e = e3["configs"][key]
        m = e["radius_err_mean_px"]
        return f"{m['mean']:.2f} / {m['q90']:.2f} / {e['psf_rel_l2']['median']:.3f}"

    for key, label, rep in (("softdisk|4|twodist", "two distances, k = 4", "0.21 / 0.26 / 0.073"),
                            ("softdisk|6|twodist", "two distances, k = 6", "0.18 / 0.24 / 0.070"),
                            ("softdisk|8|twodist", "two distances, k = 8", "0.16 / 0.21 / 0.067"),
                            ("softdisk|6|spread", "spread over r, k = 6", "0.20 / 0.32 / 0.072"),
                            ("softdisk|6|random", "random, k = 6", "0.25 / 0.45 / 0.078"),
                            ("softdisk|6|far", "far from focus (r > 8 px), k = 6", "0.39 / 0.70 / 0.104"),
                            ("softdisk|6|near", "near focus (r < 4 px), k = 6", "2.05 / 2.52 / 0.208")):
        show(label, row(key), rep)
    all60 = np.array([trials[(60, "all")][t][0] for t in range(e3["n_trials"])])
    show("all 60 captures", f"{all60.mean():.2f} / {np.percentile(all60, 90):.2f} / "
                            f"{e3['full_budget']['softdisk']['psf_rel_l2']:.3f}", "0.15 / 0.18 / 0.071")
    show("Gaussian, two distances, k = 6: PSF distance", e3["configs"]["gaussian|6|twodist"]["psf_rel_l2"]["median"],
         "0.199", fmt="{:.3f}")
    # paired by trial: the designed six against all 60 captures of the same trial
    two6 = np.array([trials[(6, "twodist")][t][0] for t in range(e3["n_trials"])])
    two8 = np.array([trials[(8, "twodist")][t][0] for t in range(e3["n_trials"])])
    diff = two6 - all60
    rng = np.random.default_rng(0)
    boot = diff[rng.integers(0, len(diff), (10000, len(diff)))].mean(axis=1)
    show("two distances k = 6 minus all 60, paired mean (px)", diff.mean(), "0.025", fmt="{:.3f}")
    show("   ... 95% bootstrap interval (px)", span(np.percentile(boot, [2.5, 97.5]), "{:.3f}"), "0.017-0.033")
    show("gain from k = 6 to k = 8, two distances (px)", (two6 - two8).mean(), "0.014", fmt="{:.3f}")
    near = [e3["configs"][f"softdisk|{k}|near"]["radius_err_mean_px"]["mean"] for k in (4, 5, 6, 8, 12, 16)]
    show("near focus, mean error for k = 4 to 16 (px)", span(near), "about 2.1", approx=True)
    show("near focus, k = 6: fitted A, median over trials (px/dpt)", e3["configs"]["softdisk|6|near"]["A_median"],
         "1.37")
    r_meas, Dm = r1["r_meas"], r1["defocus"]
    far = r_meas > 8.0
    show("captures with r > 8 px", float(far.sum()), "38", fmt="{:.0f}")
    show("   ... of which the object is beyond the focus distance", float((far & (Dm < 0)).sum()), "36", fmt="{:.0f}")
    show("far from focus, k = 16: mean error (px)", e3["configs"]["softdisk|16|far"]["radius_err_mean_px"]["mean"],
         "0.23")
    show("random, k = 6: PSF distance, Gaussian", e3["configs"]["gaussian|6|random"]["psf_rel_l2"]["median"], "0.20")
    show("random, k = 6: PSF distance, soft disk", e3["configs"]["softdisk|6|random"]["psf_rel_l2"]["median"], "0.08")
    show("disk radius at 19.9 cm, L = 0.40 (px)", r_meas[C.DISTANCES.index("t10"), 7], "1.8", fmt="{:.1f}")
    show("lens positions of the six calibration captures",
         ", ".join(f"{L[k]:.2f}" for k in sorted({k for _, k in syn["calibration_captures"]})), "0.00, 0.29, 0.80")

    # ------------------------------------------------------------------ E4
    section("E4: deblurring (Sec. 5.4, Table 3: PSNR dB / SSIM)")
    for S, name in ((syn, "synthetic"), (real, "real")):
        show(f"{name}, no deblurring", f"{S['none']['psnr']:.2f} / {S['none']['ssim']:.3f}",
             {"synthetic": "24.29 / 0.631", "real": "16.70 / 0.451"}[name])
    table = {("synthetic", "wiener"): ("25.12 / 0.679", "25.10 / 0.675", "25.74 / 0.654", "26.23 / 0.684"),
             ("synthetic", "admm"): ("25.08 / 0.685", "25.19 / 0.672", "26.59 / 0.736", "27.16 / 0.753"),
             ("real", "wiener"): ("17.92 / 0.542", "18.00 / 0.540", "18.39 / 0.574", "18.66 / 0.593"),
             ("real", "admm"): ("17.46 / 0.548", "18.02 / 0.587", "18.86 / 0.636", "18.70 / 0.638")}
    for (name, solver), reps in table.items():
        S = syn if name == "synthetic" else real
        for cond, rep in zip(("reuse", "gaussian", "softdisk", "measured"), reps):
            show(f"{name}, {solver}, {cond}", f"{S[solver][cond]['psnr']:.2f} / {S[solver][cond]['ssim']:.3f}", rep)
    show("synthetic test settings / real test captures",
         f"{ci['e4']['synthetic']['n_test_settings']} / {ci['e4']['real']['n_test_captures']}", "24 / 84")
    ra = real["admm"]
    show("real, ADMM-TV: gain over the blurred input, soft disk (dB)", ra["softdisk"]["psnr"] - real["none"]["psnr"],
         "2.16")
    show("real, ADMM-TV: gain over the blurred input, measured (dB)", ra["measured"]["psnr"] - real["none"]["psnr"],
         "2.00")

    def paired(kind, solver, other, sign=1.0):
        v = ci["e4"][kind][solver][f"softdisk_minus_{other}"]
        lo, hi = sorted(sign * np.array(v.get("ci95_groups", v.get("ci95_settings"))))
        return f"{sign * v['mean_db']:.2f} [{lo:.2f}, {hi:.2f}]"

    show("real, ADMM-TV: soft disk minus measured (dB, 95% CI)", paired("real", "admm", "measured"),
         "0.15 [0.05, 0.26]")
    show("real, ADMM-TV: soft disk minus Gaussian", paired("real", "admm", "gaussian"), "0.83 [0.66, 1.00]")
    show("real, ADMM-TV: soft disk minus direct reuse", paired("real", "admm", "reuse"), "1.40 [0.93, 2.03]")
    show("synthetic, ADMM-TV: soft disk below the true PSF", paired("synthetic", "admm", "measured", -1.0),
         "0.57 [0.35, 0.79]")
    sa = syn["admm"]
    show("synthetic, ADMM-TV: Gaussian below the true PSF (dB)", sa["measured"]["psnr"] - sa["gaussian"]["psnr"], "1.97")
    show("synthetic, ADMM-TV: direct reuse below the true PSF (dB)", sa["measured"]["psnr"] - sa["reuse"]["psnr"],
         "2.08")
    for cond, rep in (("reuse", "1.4"), ("gaussian", "1.1")):
        show(f"real, |D| > 1.5 dpt: {cond} below measured (dB)",
             ra["measured"]["psnr_defocused"] - ra[cond]["psnr_defocused"], rep, fmt="{:.1f}")
    show("real, |D| > 1.5 dpt: soft disk below measured (dB)",
         ra["measured"]["psnr_defocused"] - ra["softdisk"]["psnr_defocused"], "0.02")
    show("real, Wiener: soft disk below measured (dB, 95% CI)", paired("real", "wiener", "measured", -1.0),
         "0.27 [0.21, 0.32]")
    show("real, Wiener: soft disk minus Gaussian (dB)", ci["e4"]["real"]["wiener"]["softdisk_minus_gaussian"]["mean_db"],
         "0.39")

    # ------------------------------------------------------------------ E5
    section("E5: depth from defocus over all 105 pairs of lens positions (Sec. 5.5)")
    e5 = load("e5_dfd.json")
    show("focus breathing gamma, 15 lens positions x 2 distances", e5["calibration"]["breathing_beta"], "0.087",
         fmt="{:.3f}")
    gammas = []
    six_idx = (0, 5, 14)
    for ref in six_idx:                             # the same fit from the six calibration captures only
        logs, dL = [], []
        for name in e5["calibration"]["folders"]:
            cen = np.load(PROC / f"dots_{name}.npz")["centres"]
            src = cen[ref].reshape(-1, 2).copy()
            src[field_position(src) > 0.45] = np.nan
            for k in six_idx:
                if k != ref:
                    s, _, _, _ = align.similarity_from_points(src, cen[k].reshape(-1, 2))
                    logs.append(np.log(s))
                    dL.append(L[k] - L[ref])
        logs, dL = np.array(logs), np.array(dL)
        gammas.append(-(dL * logs).sum() / (dL * dL).sum())
    show("   ... from the six calibration captures only", span(gammas, "{:.3f}"), "nearly the same", approx=True)
    P = np.load(RES / "e5_all_pairs.npz")
    z = P["z"]
    rel = {}
    for n in ("softdisk", "gaussian"):
        z_est = 1000.0 / P[n]                                     # (pair, distance, patch), mm
        rel[n] = 100 * np.sqrt(np.mean(((z_est - z[None, :, None]) / z[None, :, None]) ** 2, axis=(1, 2)))
    show("pairs / patches per distance", f"{len(P['pairs'])} / {P['softdisk'].shape[2]}", "105 / 18")
    sd = rel["softdisk"]
    show("soft disk: relative RMS error of a pair, mean (%)", sd.mean(), "4.3", fmt="{:.1f}")
    show("soft disk: ... median / largest (%)", f"{np.median(sd):.1f} / {sd.max():.1f}", "4.2 / 9.8")
    show("soft disk: pairs below 5% (%)", 100 * np.mean(sd < 5), "90", fmt="{:.0f}")
    show("always answering 25 cm (%)", 100 * np.sqrt(np.mean(((250.0 - z) / z) ** 2)), "10", fmt="{:.0f}")
    ga = rel["gaussian"]
    show("Gaussian: relative RMS error of a pair, mean / largest (%)", f"{ga.mean():.0f} / {ga.max():.0f}", "21 / 54")
    at_end = np.mean((P["gaussian"] <= 2.6 + 1e-9) | (P["gaussian"] >= 6.2 - 1e-9))
    show("Gaussian: estimates at an end of the search range (%)", 100 * at_end, "a quarter", fmt="{:.0f}", approx=True)
    show("soft disk better than Gaussian (% of pairs)", 100 * np.mean(sd < ga), "95", fmt="{:.0f}")
    err = (1000.0 / P["softdisk"] - z[None, :, None]).mean(axis=(0, 2))      # mean signed error per distance, mm
    show("soft disk: mean error over all estimates (mm)", float(err.mean()), "-5", fmt="{:.0f}")
    order = np.argsort(z)
    show("   ... at the three nearer distances (mm)", span(-err[order[:3]], "{:.0f}"), "7-10")
    show("   ... at the two farther distances, largest (mm)", float(np.abs(err[order[3:]]).max()), "under 2",
         fmt="{:.1f}", approx=True)
    dpt_err = (P["softdisk"] - 1000.0 / z[None, :, None]).mean(axis=(0, 2))
    show("   ... in dioptres, three nearer distances", span(dpt_err[order[:3]]), "0.13-0.16")
    drift = load("focus_drift.json")["summary"]
    show("best-focus drift between sweeps, RMS (dpt)", drift["rms_dioptres"], "0.05")

    # ------------------------------------------------------------------ E6
    section("E6: deblurring at an estimated distance (Sec. 5.6, PSNR gain over the blurred input, dB)")
    g6 = load("e6_blind_distance.json")["gain_db"]
    pairs = [f"{a}-{b}" for a, b in ((4, 12), (6, 11), (2, 14), (0, 8))]
    for solver, rep_est, rep_known in (("admm", "2.15-2.20", "2.16"), ("wiener", "1.71-1.75", "1.69")):
        show(f"soft disk, {solver}: z from two captures, four pairs",
             span([g6[f"{solver} softdisk z from {p}"] for p in pairs]), rep_est)
        show(f"soft disk, {solver}: true z", g6[f"{solver} softdisk z from known"], rep_known)
    show("Gaussian, admm, L = 0 and 0.46: true z / estimated z",
         f"{g6['admm gaussian z from known']:.2f} / {g6['admm gaussian z from 0-8']:.2f}", "1.32 / 0.32")
    dr = six.scale(0.4) * (1000.0 / 240.0 - 1000.0 / 250.0)
    show("radius change for a 4% distance error at 25 cm (px)", dr, "about 0.3", fmt="{:.2f}", approx=True)

    # ------------------------------------------------------------------ run time
    section("Run time (Sec. 2)")
    bank = PSFBank()
    t0 = time.time()
    bank.calibrate("softdisk", bank.calibration_set())
    show("six-capture calibration on this machine (s)", time.time() - t0, "minutes on a laptop CPU", fmt="{:.0f}",
         approx=True)

    print(f"\n{n_mismatch} value(s) differ from the report after rounding" + (" (marked <>)." if n_mismatch else "."))


if __name__ == "__main__":
    main()

"""Bootstrap confidence intervals for the headline numbers.

E1: the blur scale A (px per dioptre). The radius line r = A |1000/z - a - b L|
    is refitted to the per-capture radii of E1 with the seven distances
    resampled with replacement, so the interval reflects distance-to-distance
    variation, not only the scatter of individual captures.
E4: PSNR differences between the soft-disk model and each other PSF, paired on
    the same test sample. Real captures: 84 test captures; the interval is given
    both for resampling captures and for resampling whole (distance, pattern)
    groups, which keeps the correlation between captures of one sweep.
    Synthetic: 24 test settings (each the mean over six images).

Run after e1_blur_vs_distance.py, e4_real.py and e4_synthetic.py.
Outputs results/ci.json
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from blurcal import config as C

B = 10000
SEED = 0


def interval(samples):
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return [float(lo), float(hi)]


def bootstrap_mean(d, rng):
    idx = rng.integers(0, len(d), (B, len(d)))
    return interval(d[idx].mean(axis=1))


def cluster_bootstrap_mean(d, groups, rng):
    ids = [np.nonzero((groups == g).all(axis=1))[0] for g in np.unique(groups, axis=0)]
    means = []
    for _ in range(B):
        sel = np.concatenate([ids[j] for j in rng.integers(0, len(ids), len(ids))])
        means.append(d[sel].mean())
    return interval(np.array(means)), len(ids)


def fit_A(r, dpt, L, rows):
    """Least-squares fit of r = A |dpt - a - b L| to the rows (distance indices) given."""
    rr = r[rows].ravel()
    zz = np.repeat(dpt[rows], len(L))
    LL = np.tile(L, len(rows))
    ok = np.isfinite(rr)
    rr, zz, LL = rr[ok], zz[ok], LL[ok]

    def resid(p):
        q = p[1] + p[2] * LL                                          # 1/zf; the blur scale grows as 1/(1 - f/zf)
        return p[0] / (1.0 - C.FOCAL_MM * q / 1000.0) * np.abs(zz - q) - rr
    sol = least_squares(resid, [2.0, 11.6, -14.1])
    return sol.x


def e1_interval(rng):
    Z = np.load(C.PROC_DIR / "zones.npz")
    r = np.load(C.PROC_DIR / "e1_radius.npz")["r_meas"]
    dpt = 1000.0 / Z["z_mm"]
    L = C.LENS_POSITIONS
    A_all = fit_A(r, dpt, L, np.arange(7))[0]
    As = []
    for _ in range(2000):
        rows = rng.integers(0, 7, 7)
        if len(np.unique(rows)) < 3:          # A and the focus map are not separable with fewer distances
            continue
        As.append(fit_A(r, dpt, L, rows)[0])
    As = np.array(As)
    nominal = C.NOMINAL_A0
    return {"A_radius_fit": float(A_all), "A_ci95": interval(As),
            "A_rel_halfwidth_percent": float(100 * (np.percentile(As, 97.5) - np.percentile(As, 2.5)) / 2 / A_all),
            "nominal_A": nominal, "n_resamples": int(len(As))}


def e4_intervals(rng):
    out = {}
    others = ["measured", "gaussian", "reuse"]
    R = np.load(C.PROC_DIR / "e4_real.npz")
    m = R["is_test"]
    groups = R["rows"][m][:, :2]
    out["real"] = {"n_test_captures": int(m.sum())}
    for solver in ("admm", "wiener"):
        sd = R[f"{solver}_softdisk"][m]
        res = {"softdisk_psnr": float(sd.mean())}
        for o in others:
            d = sd - R[f"{solver}_{o}"][m]
            ci_c, ng = cluster_bootstrap_mean(d, groups, rng)
            res[f"softdisk_minus_{o}"] = {"mean_db": float(d.mean()), "ci95_captures": bootstrap_mean(d, rng),
                                          "ci95_groups": ci_c, "n_groups": ng,
                                          "softdisk_better_fraction": float(np.mean(d > 0))}
        out["real"][solver] = res
    S = np.load(C.PROC_DIR / "e4_synthetic.npz")
    out["synthetic"] = {"n_test_settings": int(len(S["admm_softdisk"]))}
    for solver in ("admm", "wiener"):
        sd = S[f"{solver}_softdisk"]
        res = {"softdisk_psnr": float(sd.mean())}
        for o in others:
            d = sd - S[f"{solver}_{o}"]
            res[f"softdisk_minus_{o}"] = {"mean_db": float(d.mean()), "ci95_settings": bootstrap_mean(d, rng),
                                          "softdisk_better_fraction": float(np.mean(d > 0))}
        out["synthetic"][solver] = res
    return out


def main():
    rng = np.random.default_rng(SEED)
    summary = {"n_bootstrap": B, "e1": e1_interval(rng), "e4": e4_intervals(rng)}
    (C.RESULTS_DIR / "ci.json").write_text(json.dumps(summary, indent=1))
    e1 = summary["e1"]
    print(f"E1: A = {e1['A_radius_fit']:.3f} px/dioptre, 95% CI [{e1['A_ci95'][0]:.3f}, {e1['A_ci95'][1]:.3f}]"
          f" (+-{e1['A_rel_halfwidth_percent']:.1f}%), nominal {e1['nominal_A']:.3f}")
    for kind in ("real", "synthetic"):
        for solver in ("admm", "wiener"):
            res = summary["e4"][kind][solver]
            print(f"E4 {kind} {solver}: soft disk {res['softdisk_psnr']:.2f} dB")
            for key, v in res.items():
                if key.startswith("softdisk_minus"):
                    ci = v.get("ci95_groups", v.get("ci95_settings"))
                    extra = f"  captures [{v['ci95_captures'][0]:+.2f}, {v['ci95_captures'][1]:+.2f}]" if "ci95_captures" in v else ""
                    print(f"   {key:26s} {v['mean_db']:+.2f} dB  CI [{ci[0]:+.2f}, {ci[1]:+.2f}]{extra}"
                          f"  better in {100 * v['softdisk_better_fraction']:.0f}%")


if __name__ == "__main__":
    main()

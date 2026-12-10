"""E4 (real): deblurring real defocused captures of the noise patterns.

A defocused capture of a random pattern is restored with each candidate PSF
and compared with the in-focus capture of the same pattern at the same
distance. Because the reference is a photograph and not an ideal sharp scene,
every PSF here is relative to the in-focus capture (see blurcal.psfs).

Registration: focus breathing rescales the image between lens positions. The
scale and shift come from the dot-grid captures at the same two lens positions
(dots near the evaluated crop), refined by a small search that minimises the
re-blur error of the reference. The same registration is used for every
condition.

Regularisation weights are chosen per condition on one calibration distance
(t6) and applied unchanged to the three test distances.

Outputs results/e4_real.json, data/processed/e4_real.npz
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from skimage.metrics import structural_similarity

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from blurcal import align
from blurcal import config as C
from blurcal import deconv
from blurcal.dots import field_position
from blurcal.psfs import REUSE_DISTANCE, TEST_DISTANCES, PSFBank
from blurcal.rawio import load_normalized

CONDITIONS = ["none", "reuse", "gaussian", "softdisk", "measured"]
PATTERNS = ["train-20", "train-50"]
VAL_DISTANCE = "t6"
NSR_GRID = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]
LAM_GRID = [3e-4, 1e-3, 3e-3, 1e-2, 3e-2]
HALF = 320          # half-size of the processed crop
MARGIN = 80         # excluded border when scoring
EXAMPLE = ("t7", "train-20", 2)


def register(bank, cen, d, k, ref, img, kern):
    """Reference capture resampled into the geometry of the defocused capture (centre crop)."""
    cy, cx = C.H // 2, C.W // 2
    sl = (slice(cy - HALF, cy + HALF), slice(cx - HALF, cx + HALF))
    inner = (slice(MARGIN, -MARGIN), slice(MARGIN, -MARGIN))
    src = cen[bank.k_ref[d]].reshape(-1, 2).copy()
    src[field_position(src) > 0.45] = np.nan            # dots around the crop only
    s, t, rms, n = align.similarity_from_points(src, cen[k].reshape(-1, 2))
    target = img[sl][inner]
    c0 = np.array([cx, cy], float)
    best = None
    for ds in np.linspace(-0.003, 0.003, 13):
        refw = align.warp_to(ref, s + ds, t - ds * c0, ref.shape)[sl]
        rb = deconv.blur(refw, kern)
        sh = align.subpixel_shift(target, rb[inner])
        rb = align.apply_shift(rb, sh)[inner]
        g, o = align.affine_intensity(rb, target)
        err = np.sqrt(np.mean((g * rb + o - target) ** 2))
        if best is None or err < best[0]:
            best = (err, align.apply_shift(refw, sh), ds, sh)
    return img[sl], best[1], {"dot_fit_rms_px": rms, "scale": s + best[2], "reblur_rms": best[0]}


def score(x, ref):
    a, b = x[MARGIN:-MARGIN, MARGIN:-MARGIN], ref[MARGIN:-MARGIN, MARGIN:-MARGIN]
    g, o = align.affine_intensity(a, b)
    a = g * a + o
    return deconv.psnr(a, b), structural_similarity(a, b, data_range=1.0)


def main():
    t0 = time.time()
    bank = PSFBank()
    cal6 = bank.calibration_set()
    models = {"gaussian": bank.calibrate("gaussian", cal6), "softdisk": bank.calibrate("softdisk", cal6)}
    d_reuse = C.DISTANCES.index(REUSE_DISTANCE)

    dist_names = [VAL_DISTANCE] + TEST_DISTANCES
    grids = {"wiener": NSR_GRID, "admm": LAM_GRID}
    rows = []            # (dist index, pattern index, lens idx, defocus)
    res = {s: {c: [] for c in CONDITIONS if c != "none"} for s in grids}
    res_none, reg_info, examples = [], [], {}
    for name in dist_names:
        d = C.DISTANCES.index(name)
        cen = np.load(C.PROC_DIR / f"dots_{name}.npz")["centres"]
        for pi, pat in enumerate(PATTERNS):
            ref = load_normalized(name, pat, int(bank.k_ref[d]))
            for k in range(C.N_LENS):
                if k == bank.k_ref[d]:
                    continue
                ks = {
                    "reuse": bank.measured_relative_kernel(d_reuse, k),
                    "gaussian": bank.model_relative_kernel(models["gaussian"], d, k),
                    "softdisk": bank.model_relative_kernel(models["softdisk"], d, k),
                    "measured": bank.measured_relative_kernel(d, k),
                }
                y, x, info = register(bank, cen, d, k, ref, load_normalized(name, pat, k), ks["measured"])
                rows.append((d, pi, k, float(bank.full.defocus(bank.z_mm[d], bank.L[k]))))
                reg_info.append(info)
                res_none.append(score(y, x))
                is_ex = (name, pat, k) == EXAMPLE
                if is_ex:
                    examples["blurred"], examples["reference"] = y, x
                for cond, kern in ks.items():
                    res["wiener"][cond].append([score(deconv.wiener(y, kern, nsr), x) for nsr in NSR_GRID])
                    out = []
                    for hi, lam in enumerate(LAM_GRID):
                        xa = deconv.admm_tv(y, kern, lam, iters=100)
                        out.append(score(xa, x))
                        if is_ex:
                            examples[(cond, hi)] = xa
                    res["admm"][cond].append(out)
            print(f"{name} {pat} done  {time.time() - t0:.0f}s", flush=True)

    rows = np.array(rows)
    res_none = np.array(res_none)
    val = rows[:, 0] == C.DISTANCES.index(VAL_DISTANCE)
    test = ~val
    strong = test & (np.abs(rows[:, 3]) > 1.5)
    summary = {"patterns": PATTERNS, "validation_distance": VAL_DISTANCE, "test_distances": TEST_DISTANCES,
               "models": {n: m.to_dict() for n, m in models.items()},
               "registration": {"dot_fit_rms_px_median": float(np.median([r["dot_fit_rms_px"] for r in reg_info])),
                                "reblur_rms_median": float(np.median([r["reblur_rms"] for r in reg_info]))},
               "none": {"psnr": float(res_none[test, 0].mean()), "ssim": float(res_none[test, 1].mean()),
                        "psnr_defocused": float(res_none[strong, 0].mean()), "ssim_defocused": float(res_none[strong, 1].mean())}}
    per_capture = {"none": res_none[:, 0]}
    best_h = {}
    for solver in grids:
        summary[solver] = {}
        for cond in res[solver]:
            arr = np.array(res[solver][cond])                # (capture, hyper, 2)
            h = int(np.argmax(arr[val, :, 0].mean(axis=0)))
            best_h[(solver, cond)] = h
            summary[solver][cond] = {"psnr": float(arr[test, h, 0].mean()), "ssim": float(arr[test, h, 1].mean()),
                                     "psnr_defocused": float(arr[strong, h, 0].mean()),
                                     "ssim_defocused": float(arr[strong, h, 1].mean()), "hyper": grids[solver][h]}
            for pi, pat in enumerate(PATTERNS):
                msk = strong & (rows[:, 1] == pi)
                summary[solver][cond][f"psnr_defocused_{pat}"] = float(arr[msk, h, 0].mean())
            per_capture[f"{solver}_{cond}"] = arr[:, h, 0]
    for pi, pat in enumerate(PATTERNS):
        summary["none"][f"psnr_defocused_{pat}"] = float(res_none[strong & (rows[:, 1] == pi), 0].mean())
    (C.RESULTS_DIR / "e4_real.json").write_text(json.dumps(summary, indent=1))
    np.savez(C.PROC_DIR / "e4_real.npz", rows=rows, is_test=test, **per_capture,
             example_reference=examples["reference"], example_blurred=examples["blurred"],
             **{f"example_{c}": examples[(c, best_h[("admm", c)])] for c in res["admm"]})

    print(f"\ndone in {(time.time() - t0) / 60:.1f} min; registration: {summary['registration']}")
    print(f"{'condition':10s}  Wiener PSNR/SSIM   ADMM-TV PSNR/SSIM   | defocused only (|D|>1.5): Wiener  ADMM-TV")
    n = summary["none"]
    print(f"{'none':10s}  {n['psnr']:6.2f} / {n['ssim']:.3f}   {'':17s}   | {n['psnr_defocused']:6.2f}")
    for cond in CONDITIONS[1:]:
        w, a = summary["wiener"][cond], summary["admm"][cond]
        print(f"{cond:10s}  {w['psnr']:6.2f} / {w['ssim']:.3f}    {a['psnr']:6.2f} / {a['ssim']:.3f}     | {w['psnr_defocused']:6.2f}  {a['psnr_defocused']:6.2f}"
              f"   (nsr {w['hyper']:g}, lam {a['hyper']:g})")


if __name__ == "__main__":
    main()

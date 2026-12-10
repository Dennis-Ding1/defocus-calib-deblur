"""E4 (synthetic): does the predicted PSF deblur as well as the measured one?

Sharp natural images are blurred with the measured lens PSF of a held-out
setting, noise is added, and the result is deconvolved with each candidate PSF
using Wiener filtering and TV-regularised ADMM. The ground truth is exact, so
PSNR and SSIM measure what a PSF error costs.

Conditions
  none        no deblurring
  reuse       measured PSF at the same lens position but another distance (238.7 mm):
              a focal-stack calibration that ignores the depth change
  gaussian    Gaussian lens model, calibrated from 6 dot-grid captures
  softdisk    soft-edged disk lens model, same 6 captures
  measured    measured PSF of the test setting itself (upper bound)

Regularisation weights are chosen per condition on two validation images and
then applied unchanged to the six test images.

Outputs results/e4_synthetic.json, data/processed/e4_synthetic.npz, example crops in results/figures.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from skimage import color, data
from skimage.metrics import structural_similarity

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from blurcal import config as C
from blurcal import deconv
from blurcal.psfs import REUSE_DISTANCE, TEST_DISTANCES, PSFBank

CONDITIONS = ["none", "reuse", "gaussian", "softdisk", "measured"]
LENS_IDX = [0, 2, 4, 6, 8, 10, 12, 14]
NOISE_SIGMA = 0.01
NSR_GRID = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]
LAM_GRID = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]
MARGIN = 32
VAL_IMAGES = ["coins", "rocket"]
TEST_IMAGES = ["camera", "astronaut", "coffee", "chelsea", "brick", "text"]


def load_image(name):
    im = getattr(data, name)()
    im = color.rgb2gray(im) if im.ndim == 3 else im.astype(np.float64) / 255.0
    return im.astype(np.float32)


def score(x, ref):
    a, b = x[MARGIN:-MARGIN, MARGIN:-MARGIN], ref[MARGIN:-MARGIN, MARGIN:-MARGIN]
    return deconv.psnr(a, b), structural_similarity(a, b, data_range=1.0)


def main():
    t0 = time.time()
    bank = PSFBank()
    cal6 = bank.calibration_set()
    models = {
        "gaussian": bank.calibrate("gaussian", cal6),
        "softdisk": bank.calibrate("softdisk", cal6),
    }
    print("calibration captures (folder, lens idx):", [(C.DISTANCES[c.tag[0]], c.tag[1]) for c in cal6])
    for name, m in models.items():
        print(f"  {name:10s} A={m.A:.3f} a={m.a:.3f} b={m.b:.3f} s0={m.s0:.3f} c={m.c:.3f}")

    d_reuse = C.DISTANCES.index(REUSE_DISTANCE)
    settings = [(C.DISTANCES.index(n), k) for n in TEST_DISTANCES for k in LENS_IDX]

    def kernels(d, k):
        return {
            "reuse": bank.measured_lens_kernel(d_reuse, k),
            "gaussian": bank.model_lens_kernel(models["gaussian"], d, k),
            "softdisk": bank.model_lens_kernel(models["softdisk"], d, k),
            "measured": bank.measured_lens_kernel(d, k),
        }

    rng = np.random.default_rng(0)
    images = {n: load_image(n) for n in VAL_IMAGES + TEST_IMAGES}
    # results[solver][condition] -> array (image, setting, hyper, 2)
    grids = {"wiener": NSR_GRID, "admm": LAM_GRID}
    res = {s: {c: np.zeros((len(images), len(settings), len(grids[s]), 2)) for c in CONDITIONS if c != "none"} for s in grids}
    res_none = np.zeros((len(images), len(settings), 2))
    examples = {}
    for si, (d, k) in enumerate(settings):
        ks = kernels(d, k)
        for ii, (name, x) in enumerate(images.items()):
            y = deconv.blur(x, ks["measured"]) + rng.normal(0, NOISE_SIGMA, x.shape).astype(np.float32)
            res_none[ii, si] = score(y, x)
            for cond, kern in ks.items():
                for hi, nsr in enumerate(NSR_GRID):
                    res["wiener"][cond][ii, si, hi] = score(deconv.wiener(y, kern, nsr), x)
                for hi, lam in enumerate(LAM_GRID):
                    xa = deconv.admm_tv(y, kern, lam, iters=100)
                    res["admm"][cond][ii, si, hi] = score(xa, x)
                    if name == "camera" and (C.DISTANCES[d], k) == ("t7", 6):
                        examples[(cond, hi)] = xa
                if name == "camera" and (C.DISTANCES[d], k) == ("t7", 6):
                    examples["blurred"], examples["sharp"] = y, x
        print(f"setting {si + 1}/{len(settings)} ({C.DISTANCES[d]}, L idx {k})  {time.time() - t0:.0f}s", flush=True)

    n_val = len(VAL_IMAGES)
    D = np.array([bank.full.defocus(bank.z_mm[d], bank.L[k]) for d, k in settings])
    summary = {"noise_sigma": NOISE_SIGMA, "test_images": TEST_IMAGES, "validation_images": VAL_IMAGES,
               "settings": [(C.DISTANCES[d], int(k)) for d, k in settings], "defocus_dioptres": D.tolist(),
               "models": {n: m.to_dict() for n, m in models.items()},
               "calibration_captures": [(C.DISTANCES[c.tag[0]], int(c.tag[1])) for c in cal6],
               "none": {"psnr": float(res_none[n_val:, :, 0].mean()), "ssim": float(res_none[n_val:, :, 1].mean())}}
    per_setting = {"none": res_none[n_val:, :, 0].mean(axis=0)}
    best_h = {}
    for solver in grids:
        summary[solver] = {}
        for cond in res[solver]:
            arr = res[solver][cond]
            h = int(np.argmax(arr[:n_val, :, :, 0].mean(axis=(0, 1))))       # chosen on validation images
            best_h[(solver, cond)] = h
            test = arr[n_val:, :, h]
            summary[solver][cond] = {"psnr": float(test[..., 0].mean()), "ssim": float(test[..., 1].mean()),
                                     "hyper": grids[solver][h]}
            per_setting[f"{solver}_{cond}"] = test[..., 0].mean(axis=0)
    # blurred-only subsets: where defocus is clearly resolved
    strong = np.abs(D) > 1.5
    for solver in grids:
        for cond in res[solver]:
            arr = res[solver][cond][n_val:, :, best_h[(solver, cond)]]
            summary[solver][cond]["psnr_defocused"] = float(arr[:, strong, 0].mean())
            summary[solver][cond]["ssim_defocused"] = float(arr[:, strong, 1].mean())
    summary["none"]["psnr_defocused"] = float(res_none[n_val:, strong, 0].mean())
    summary["none"]["ssim_defocused"] = float(res_none[n_val:, strong, 1].mean())
    (C.RESULTS_DIR / "e4_synthetic.json").write_text(json.dumps(summary, indent=1))
    np.savez(C.PROC_DIR / "e4_synthetic.npz", defocus=D, **{k: v for k, v in per_setting.items()},
             example_sharp=examples["sharp"], example_blurred=examples["blurred"],
             **{f"example_{c}": examples[(c, best_h[("admm", c)])] for c in res["admm"]})

    print(f"\ndone in {(time.time() - t0) / 60:.1f} min")
    print(f"{'condition':10s}  Wiener PSNR/SSIM   ADMM-TV PSNR/SSIM   | defocused only: Wiener  ADMM-TV")
    print(f"{'none':10s}  {summary['none']['psnr']:6.2f} / {summary['none']['ssim']:.3f}   {'':17s}   | {summary['none']['psnr_defocused']:6.2f}")
    for cond in CONDITIONS[1:]:
        w, a = summary["wiener"][cond], summary["admm"][cond]
        print(f"{cond:10s}  {w['psnr']:6.2f} / {w['ssim']:.3f}    {a['psnr']:6.2f} / {a['ssim']:.3f}     | {w['psnr_defocused']:6.2f}  {a['psnr_defocused']:6.2f}"
              f"   (nsr {w['hyper']:g}, lam {a['hyper']:g})")


if __name__ == "__main__":
    main()

"""E6: deblurring without being told the distance.

The distance of each scene is first estimated from two of its own photos (E5),
then that estimate replaces the true distance in the PSF used for deblurring.
Everything else follows E4 (real): same photos, registration, scoring and
regularisation weights (read from results/e4_real.json), so the only change
is where z comes from.

Outputs results/e6_blind_distance.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import e4_real as E4
import e5_depth_from_defocus as E5
from blurcal import align, deconv
from blurcal import config as C
from blurcal.psfs import SIGMA_FLOOR, TEST_DISTANCES, PSFBank
from blurcal.rawio import load_normalized


def relative_kernel(bank, model, z_mm, d, k):
    """bank.model_relative_kernel with the photo's distance replaced by z_mm.

    The reference photo's own blur only serves the scoring, so it keeps the true distance.
    """
    from blurcal import psfmodel
    p = model.psf_params(z_mm, bank.L[k])
    pr = model.psf_params(bank.z_mm[d], bank.L[bank.k_ref[d]])
    if model.kind == "gaussian":
        return psfmodel.kernel(model.kind, (max(np.sqrt(max(p[0] ** 2 - pr[0] ** 2, 0.0)), SIGMA_FLOOR),), None)
    s = np.sqrt(max(p[1] ** 2 - pr[1] ** 2 - pr[0] ** 2 / 4.0, 0.0))
    return psfmodel.kernel(model.kind, (p[0], max(s, SIGMA_FLOOR)), None)


def main():
    t0 = time.time()
    bank = PSFBank()
    models = {n: bank.calibrate(n, bank.calibration_set()) for n in ("softdisk", "gaussian")}
    saved = json.loads((C.RESULTS_DIR / "e4_real.json").read_text())
    beta, c0, _ = E5.breathing(E5.CAL_FOLDERS)
    L = C.LENS_POSITIONS

    # distance of every (model, pair, test distance, pattern): median of its 3 x 3 patches
    z_est = {}
    for (k1, k2) in E5.PAIRS:
        s = float(np.exp(-beta * (L[k1] - L[k2])))
        for n, m in models.items():
            stacks = E5.transfer_stacks(m, L[k1], L[k2], s)
            for name in TEST_DISTANCES:
                for pat in E4.PATTERNS:
                    I1 = load_normalized(name, pat, k1)
                    I2 = align.warp_to(load_normalized(name, pat, k2), s, c0 * (1.0 - s), (C.H, C.W))
                    z_est[(n, k1, k2, name, pat)] = 1000.0 / float(np.median(E5.estimate(stacks, I1, I2)[0]))
        print(f"pair {k1}-{k2}  {time.time() - t0:.0f}s", flush=True)

    sources = ["known"] + [f"{a}-{b}" for a, b in E5.PAIRS]
    out = {(sv, n, src): [] for sv in ("wiener", "admm") for n in models for src in sources}
    none, rows = [], []
    for name in TEST_DISTANCES:
        d = C.DISTANCES.index(name)
        cen = np.load(C.PROC_DIR / f"dots_{name}.npz")["centres"]
        for pat in E4.PATTERNS:
            ref = load_normalized(name, pat, int(bank.k_ref[d]))
            for k in range(C.N_LENS):
                if k == bank.k_ref[d]:
                    continue
                y, x, _ = E4.register(bank, cen, d, k, ref, load_normalized(name, pat, k), bank.measured_relative_kernel(d, k))
                none.append(E4.score(y, x)[0])
                rows.append((name, pat, k))
                for n, m in models.items():
                    for src in sources:
                        z = bank.z_mm[d] if src == "known" else z_est[(n, *map(int, src.split("-")), name, pat)]
                        h = relative_kernel(bank, m, z, d, k)
                        out[("wiener", n, src)].append(E4.score(deconv.wiener(y, h, saved["wiener"][n]["hyper"]), x)[0])
                        out[("admm", n, src)].append(E4.score(deconv.admm_tv(y, h, saved["admm"][n]["hyper"], iters=100), x)[0])
            print(f"{name} {pat}  {time.time() - t0:.0f}s", flush=True)

    base = float(np.mean(none))
    summary = {"n_photos": len(rows), "no_deblurring_psnr": base,
               "saved_e4_gain": {f"{sv} {n}": saved[sv][n]["psnr"] - saved["none"]["psnr"]
                                 for sv in ("wiener", "admm") for n in models},
               "gain_db": {f"{sv} {n} z from {src}": float(np.mean(v)) - base for (sv, n, src), v in out.items()},
               "z_est_mm": {" ".join(map(str, key)): v for key, v in z_est.items()}}
    (C.RESULTS_DIR / "e6_blind_distance.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: summary[k] for k in ("saved_e4_gain", "gain_db")}, indent=1))


if __name__ == "__main__":
    main()

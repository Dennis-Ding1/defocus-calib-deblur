"""E5 over every pair of focus settings: depth from defocus for all 105 pairs of lens positions.

Uses the estimator, calibration (six dot-grid captures at 19.9 and 29.8 cm)
and focus-breathing correction of e5_depth_from_defocus.py unchanged, but runs
it for every pair (k1 < k2) of the 15 lens positions instead of four chosen
pairs. The report's E5 numbers and Fig. 8b-c come from this output; the
summary statistics are printed by report_numbers.py.

Outputs results/e5_all_pairs.npz:
    pairs              (105, 2) lens-position indices of each pair
    L, z               lens positions and true distances (mm) of the five test folders
    softdisk, gaussian (105, 5, 18) estimated object dioptres per pair, distance and patch
"""
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import e5_depth_from_defocus as E5
from blurcal import align
from blurcal import config as C
from blurcal.psfs import PSFBank
from blurcal.rawio import load_normalized

OUT = C.RESULTS_DIR / "e5_all_pairs.npz"


def main():
    bank = PSFBank()
    cal = bank.calibration_set(folders=E5.CAL_FOLDERS)
    models = {n: bank.calibrate(n, cal) for n in ("softdisk", "gaussian")}
    for n, m in models.items():
        print(n, m, flush=True)
    beta, c0, _ = E5.breathing(E5.CAL_FOLDERS)
    L = C.LENS_POSITIONS
    z = np.array([bank.z_mm[C.DISTANCES.index(n)] for n in E5.TEST_FOLDERS])

    images = {}                     # each capture is loaded once and reused by all pairs

    def img(folder, pattern, k):
        if (folder, pattern, k) not in images:
            images[(folder, pattern, k)] = load_normalized(folder, pattern, k).astype(np.float32)
        return images[(folder, pattern, k)]

    pairs = list(combinations(range(C.N_LENS), 2))
    est = {n: np.zeros((len(pairs), len(z), E5.GRID ** 2 * len(E5.PATTERNS))) for n in models}
    t0 = time.time()
    for i, (k1, k2) in enumerate(pairs):
        s = float(np.exp(-beta * (L[k1] - L[k2])))          # magnification of capture 1 relative to capture 2
        stacks = {n: E5.transfer_stacks(m, L[k1], L[k2], s) for n, m in models.items()}
        for d, folder in enumerate(E5.TEST_FOLDERS):
            row = {n: [] for n in models}
            for pattern in E5.PATTERNS:
                # resample capture 2 into the geometry of capture 1 (focus breathing)
                I2 = align.warp_to(img(folder, pattern, k2), s, c0 * (1.0 - s), (C.H, C.W))
                for n in models:
                    row[n].append(E5.estimate(stacks[n], img(folder, pattern, k1), I2)[0])
            for n in models:
                est[n][i, d] = np.concatenate(row[n])
        if i % 5 == 4:
            print(f"{i + 1}/{len(pairs)} pairs  {(time.time() - t0) / 60:.1f} min", flush=True)
    np.savez(OUT, pairs=np.array(pairs), L=L, z=z, **est)
    print(f"wrote {OUT.relative_to(C.ROOT)}", flush=True)


if __name__ == "__main__":
    main()

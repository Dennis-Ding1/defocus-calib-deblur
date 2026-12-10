"""Fit the Gaussian and soft-disk PSF models to every extracted dot profile.

Per dot, four fits are stored (index along axis -2 of the output arrays):
    0  gaussian, full azimuthal profile
    1  softdisk, full azimuthal profile
    2  softdisk, field-radial sector profile
    3  softdisk, field-tangential sector profile
The dot radius R is a free parameter of every fit: lens distortion makes the
local magnification differ from the grid-average pitch by about 1%.

Output: data/processed/fits_<dist>.npz
"""
import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from blurcal import config as C
from blurcal.fit import DOT_RADIUS_OVER_PITCH, fit_profile

FITS = [("gaussian", 0), ("softdisk", 0), ("softdisk", 1), ("softdisk", 2)]


def process(dist):
    t0 = time.time()
    z = np.load(C.PROC_DIR / f"dots_{dist}.npz")
    prof, cnt, pitch, cen = z["profiles"], z["counts"], z["pitch"].mean(axis=1), z["centres"]
    shape = cen.shape[:3]
    params = np.full(shape + (len(FITS), 2), np.nan)   # (sigma, nan) or (r, s)
    R = np.full(shape + (len(FITS),), np.nan)
    gain = np.full(shape + (len(FITS),), np.nan)
    offset = np.full(shape + (len(FITS),), np.nan)
    rms = np.full(shape + (len(FITS),), np.nan)
    for k, i, j in np.ndindex(*shape):
        if not np.isfinite(cen[k, i, j, 0]):
            continue
        R0 = DOT_RADIUS_OVER_PITCH * pitch[k]
        for f, (model, m) in enumerate(FITS):
            res = fit_profile(prof[k, i, j, m], cnt[k, i, j, m], R0, model, fit_R=True)
            params[k, i, j, f, :len(res["params"])] = res["params"]
            R[k, i, j, f], gain[k, i, j, f] = res["R"], res["a"]
            offset[k, i, j, f], rms[k, i, j, f] = res["b"], res["rms"]
    out = C.PROC_DIR / f"fits_{dist}.npz"
    np.savez_compressed(out, params=params, R=R, gain=gain, offset=offset, rms=rms,
                        centres=cen, pitch=z["pitch"], lens_positions=z["lens_positions"],
                        fit_names=np.array(["gaussian", "softdisk", "softdisk_radial", "softdisk_tangential"]))
    return dist, int(np.isfinite(R[..., 0]).sum()), time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--distances", nargs="+", default=C.DISTANCES)
    ap.add_argument("--workers", type=int, default=7)
    args = ap.parse_args()
    with Pool(min(args.workers, len(args.distances))) as pool:
        for dist, n, dt in pool.imap_unordered(process, args.distances):
            print(f"{dist}: {n} dots fitted in {dt / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()

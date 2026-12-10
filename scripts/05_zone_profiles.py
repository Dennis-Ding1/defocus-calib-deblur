"""Average the dot profiles of each field zone and fit every PSF description to them.

For each distance, lens position and field zone (centre / mid / edge) the
normalised, radius-aligned dot profiles are averaged into one clean edge
profile, for three angular selections: full azimuth, the field-radial sector
and the field-tangential sector. Each averaged profile is then fitted with the
Gaussian model, the soft-disk model and the non-parametric radial PSF.

Output: data/processed/zones.npz with arrays indexed
    [distance, lens position, zone, selection]  (+ trailing profile / node axes)
"""
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from blurcal import config as C
from blurcal.fit import RHO, fit_profile
from blurcal.zones import ZONE_NAMES, average_profile, zone_masks

SELECTIONS = ["full", "radial", "tangential"]
FIT_INDEX = {"full": 1, "radial": 2, "tangential": 3}   # which per-dot soft-disk fit normalises each selection


def process(dist):
    from blurcal.nonparam import RadialPSF
    est = RadialPSF()
    d = np.load(C.PROC_DIR / f"dots_{dist}.npz")
    f = np.load(C.PROC_DIR / f"fits_{dist}.npz")
    shape = (C.N_LENS, len(ZONE_NAMES), len(SELECTIONS))
    out = {
        "profile": np.full(shape + (len(RHO),), np.nan), "weight": np.zeros(shape + (len(RHO),)),
        "R": np.full(shape, np.nan), "n_dots": np.zeros(shape, int), "rho_field": np.full(shape, np.nan),
        "gauss_sigma": np.full(shape, np.nan), "gauss_rms": np.full(shape, np.nan),
        "disk_r": np.full(shape, np.nan), "disk_s": np.full(shape, np.nan), "disk_rms": np.full(shape, np.nan),
        "np_h": np.full(shape + (len(est.nodes),), np.nan), "np_rms": np.full(shape, np.nan),
    }
    c0 = np.array([(C.W - 1) / 2.0, (C.H - 1) / 2.0])
    half_diag = np.linalg.norm(c0)
    for k in range(C.N_LENS):
        masks = zone_masks(f["centres"][k])
        for zi, zone in enumerate(ZONE_NAMES):
            for si, sel in enumerate(SELECTIONS):
                fi = FIT_INDEX[sel]
                res = average_profile(d["profiles"][k, :, :, si], d["counts"][k, :, :, si],
                                      f["R"][k, :, :, fi], f["gain"][k, :, :, fi], f["offset"][k, :, :, fi],
                                      masks[zone])
                if res is None:
                    continue
                y, w, R, n = res
                idx = (k, zi, si)
                out["profile"][idx], out["weight"][idx], out["R"][idx], out["n_dots"][idx] = y, w, R, n
                out["rho_field"][idx] = np.mean(np.linalg.norm(f["centres"][k][masks[zone]] - c0, axis=-1)) / half_diag
                g = fit_profile(y, w, R, "gaussian", fit_R=True)
                sd = fit_profile(y, w, R, "softdisk", fit_R=True)
                out["gauss_sigma"][idx], out["gauss_rms"][idx] = g["params"][0], g["rms"]
                out["disk_r"][idx], out["disk_s"][idx], out["disk_rms"][idx] = sd["params"][0], sd["params"][1], sd["rms"]
                out["R"][idx] = sd["R"]          # refined dot radius of the averaged profile
                nprm = est.fit(y, w, sd["R"])
                out["np_h"][idx], out["np_rms"][idx] = nprm["h"], nprm["rms"]
    return dist, out, est.nodes


def main():
    t0 = time.time()
    geo = json.loads((C.PROC_DIR / "geometry.json").read_text())
    with Pool(7) as pool:
        results = dict((r[0], r) for r in pool.imap_unordered(process, C.DISTANCES))
    nodes = results[C.DISTANCES[0]][2]
    stacked = {key: np.stack([results[d][1][key] for d in C.DISTANCES]) for key in results[C.DISTANCES[0]][1]}
    np.savez_compressed(C.PROC_DIR / "zones.npz", **stacked, rho=RHO, nodes=nodes,
                        z_mm=np.array([geo["distances"][d]["z_mm"] for d in C.DISTANCES]),
                        lens_positions=C.LENS_POSITIONS, distances=np.array(C.DISTANCES),
                        zones=np.array(ZONE_NAMES), selections=np.array(SELECTIONS))
    np.set_printoptions(precision=2, suppress=True, linewidth=200)
    print(f"done in {time.time() - t0:.0f}s")
    print("dots per (zone) at lens idx 0 / 14, t7:", stacked["n_dots"][3, 0, :, 0], stacked["n_dots"][3, 14, :, 0])
    print("centre-zone full-profile rms (x100), median over all captures:  gaussian %.3f  softdisk %.3f  non-parametric %.3f"
          % tuple(100 * np.nanmedian(stacked[k][:, :, 0, 0]) for k in ("gauss_rms", "disk_rms", "np_rms")))


if __name__ == "__main__":
    main()

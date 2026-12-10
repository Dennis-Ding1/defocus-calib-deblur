"""Locate every calibration dot and extract its super-resolved radial edge profile.

For each distance and lens position the dot-grid capture is normalised with the
black and white frames, the dots are detected and indexed consistently across
the focal stack, and three profiles are stored per dot: the full azimuthal
average, and the averages over +-30 degree sectors along the field-radial and
field-tangential directions (to expose off-axis PSF asymmetry).

Output: data/processed/dots_<dist>.npz
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from blurcal import config as C
from blurcal import dots as D
from blurcal.rawio import load_stack

RMAX, DR = 76.0, 0.25           # profile extent and bin width, px
SECTOR = np.pi / 6              # half-width of the radial / tangential sectors


def process(dist):
    dstack = load_stack(dist, "9-dots")
    black = load_stack(dist, "black")
    white = load_stack(dist, "white")
    norm = (dstack - black) / np.maximum(white - black, 1.0)
    del dstack

    det = [D.detect_dots(norm[k]) for k in range(C.N_LENS)]
    ref = int(np.argmax([len(d[0]) for d in det]))
    ref_centres = D.assemble_grid(*det[ref][:3], D.anchor_offset(*det[ref]))
    ref_pitch = det[ref][3]

    nb = int(round(RMAX / DR))
    centres = np.full((C.N_LENS, C.GRID_ROWS, C.GRID_COLS, 2), np.nan)
    pitch = np.zeros((C.N_LENS, 2))
    prof = np.full((C.N_LENS, C.GRID_ROWS, C.GRID_COLS, 3, nb), np.nan, np.float32)
    cnt = np.zeros((C.N_LENS, C.GRID_ROWS, C.GRID_COLS, 3, nb), np.float32)
    white_level = np.full((C.N_LENS, C.GRID_ROWS, C.GRID_COLS), np.nan, np.float32)
    c0 = np.array([(C.W - 1) / 2.0, (C.H - 1) / 2.0])
    for k in range(C.N_LENS):
        pts, gi, gj, p = det[k]
        off = D.match_offset(pts, gi, gj, p, ref_centres, ref_pitch)
        cen = D.refine_centres(norm[k], D.assemble_grid(pts, gi, gj, off), p)
        centres[k] = cen
        pitch[k] = D.grid_pitch(cen)
        for i in range(C.GRID_ROWS):
            for j in range(C.GRID_COLS):
                cx, cy = cen[i, j]
                if not np.isfinite(cx):
                    continue
                if min(cx, cy, C.W - 1 - cx, C.H - 1 - cy) < RMAX + 2:
                    centres[k, i, j] = np.nan
                    continue
                ang = np.arctan2(cy - c0[1], cx - c0[0])
                for m, sector in enumerate([None, (0.0, SECTOR), (np.pi / 2 - SECTOR, np.pi / 2 + 1e-9)]):
                    _, v, n = D.radial_profile(norm[k], cx, cy, RMAX, DR, sector, ang)
                    prof[k, i, j, m], cnt[k, i, j, m] = v, n
                ix, iy = int(round(cx)), int(round(cy))
                white_level[k, i, j] = (white[k] - black[k])[iy - 8:iy + 9, ix - 8:ix + 9].mean()
    out = C.PROC_DIR / f"dots_{dist}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, centres=centres, pitch=pitch, profiles=prof, counts=cnt,
                        white_level=white_level, rho=(np.arange(nb) + 0.5) * DR,
                        lens_positions=C.LENS_POSITIONS)
    return out, np.isfinite(centres[..., 0]).sum(axis=(1, 2)), pitch.mean(axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--distances", nargs="+", default=C.DISTANCES)
    args = ap.parse_args()
    np.set_printoptions(precision=1, suppress=True, linewidth=200)
    for dist in args.distances:
        t0 = time.time()
        out, n, pitch = process(dist)
        print(f"{dist}: dots per lens position {n.tolist()}  ({time.time() - t0:.0f}s)")
        print(f"      pitch {pitch}", flush=True)


if __name__ == "__main__":
    main()

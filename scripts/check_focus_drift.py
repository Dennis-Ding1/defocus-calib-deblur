"""Does best focus move between the dot-grid sweep and the noise-pattern sweeps?

The dot grid and the two noise patterns were captured in separate focus sweeps.
If the lens did not return to the same focus for the same reported lens
position, depth from defocus calibrated on the dot grid would be biased. For
each distance and sweep, image sharpness (mean squared gradient of a 600 x 600
central crop) is computed at every lens position, and the peak is located with
a parabola through the top three points of log-sharpness. All three sweeps are
analysed identically, so the method cancels in the difference. Differences in
lens position are converted to dioptres with the slope b of the focus map.

Outputs results/focus_drift.json
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from blurcal import config as C
from blurcal.rawio import load_normalized

PATTERNS = ["9-dots", "train-20", "train-50"]


def sharpness(img, half=300):
    cy, cx = C.H // 2, C.W // 2
    c = img[cy - half:cy + half, cx - half:cx + half].astype(np.float64)
    return (np.diff(c, axis=1) ** 2).mean() + (np.diff(c, axis=0) ** 2).mean()


def peak(L, s):
    v = np.log(s)
    k = min(max(int(np.argmax(v)), 1), len(v) - 2)
    a, b, _ = np.polyfit(L[k - 1:k + 2], v[k - 1:k + 2], 2)
    return -b / (2 * a)


def main():
    L = C.LENS_POSITIONS
    b = json.loads((C.RESULTS_DIR / "model_full.json").read_text())["b"]
    out = {"best_focus_L": {}, "shift_dioptres": {}}
    shifts = []
    for d in C.DISTANCES:
        pk = {p: float(peak(L, np.array([sharpness(load_normalized(d, p, k)) for k in range(C.N_LENS)])))
              for p in PATTERNS}
        sh = {p: float(b * (pk[p] - pk["9-dots"])) for p in PATTERNS[1:]}
        out["best_focus_L"][d], out["shift_dioptres"][d] = pk, sh
        shifts += list(sh.values())
        print(d, {p: round(v, 4) for p, v in pk.items()}, {p: round(v, 3) for p, v in sh.items()})
    shifts = np.array(shifts)
    out["summary"] = {"mean_dioptres": float(shifts.mean()), "rms_dioptres": float(np.sqrt(np.mean(shifts ** 2))),
                      "max_abs_dioptres": float(np.abs(shifts).max())}
    print(out["summary"])
    (C.RESULTS_DIR / "focus_drift.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

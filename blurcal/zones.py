"""Field zones and zone-averaged dot profiles.

One dot gives a noisy edge profile; averaging the dots of a field zone gives a
clean one per capture. Dots differ slightly in radius (lens distortion) and
in gain/offset, so each profile is first normalised with its own fitted gain
and offset and shifted to the zone's median dot radius.
"""
import numpy as np

from . import config as C
from .dots import field_position
from .fit import RHO

# Normalised field radius: 0 at the frame centre, 1 at the corner.
ZONES = {"centre": (0.0, 0.3), "mid": (0.3, 0.6), "edge": (0.6, 1.01)}
ZONE_NAMES = list(ZONES)


def zone_masks(centres):
    """Boolean masks (rows, cols) per zone for one capture's dot centres."""
    fr = field_position(centres)
    ok = np.isfinite(centres[..., 0])
    return {name: ok & (fr >= lo) & (fr < hi) for name, (lo, hi) in ZONES.items()}


def average_profile(prof, cnt, R, gain, offset, mask):
    """Average the normalised, radius-aligned profiles of the dots selected by mask.

    prof, cnt: (rows, cols, n_rho); R, gain, offset: (rows, cols) from the
    per-dot fits. Returns (profile, weights, R_ref, n_dots); weights are the
    summed pixel counts per bin.
    """
    sel = np.argwhere(mask & np.isfinite(R))
    if len(sel) == 0:
        return None
    R_ref = float(np.median(R[mask & np.isfinite(R)]))
    num = np.zeros(len(RHO))
    den = np.zeros(len(RHO))
    for i, j in sel:
        y = (prof[i, j].astype(np.float64) - offset[i, j]) / gain[i, j]
        w = cnt[i, j].astype(np.float64)
        ok = w > 0
        # value of this dot's profile at rho + (R_i - R_ref), so its edge lands at R_ref
        src = RHO + (R[i, j] - R_ref)
        yi = np.interp(src, RHO[ok], y[ok], left=np.nan, right=np.nan)
        wi = np.interp(src, RHO, w, left=0.0, right=0.0)
        good = np.isfinite(yi)
        num[good] += wi[good] * yi[good]
        den[good] += wi[good]
    prof_avg = np.where(den > 0, num / np.maximum(den, 1e-12), np.nan)
    return prof_avg, den, R_ref, len(sel)

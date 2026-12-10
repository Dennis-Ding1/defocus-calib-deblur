"""Least-squares fits of PSF models to dot edge profiles.

A normalised dot profile is modelled as  b + a * F(rho; R, theta), where F is
the radial profile of a disk of radius R blurred by the PSF with parameters
theta. Gain a and offset b are solved in closed form for every trial theta
(variable projection), so the nonlinear search runs over theta only.
"""
import numpy as np
from scipy.optimize import least_squares

from .psfmodel import MODELS, DiskProfiler

RHO = (np.arange(304) + 0.5) * 0.25      # must match scripts/02_extract_dots.py
DOT_RADIUS_OVER_PITCH = 0.25             # pattern geometry: pitch = 4 x dot radius

BOUNDS = {
    "gaussian": ([0.3], [40.0]),
    "softdisk": ([0.0, 0.3], [40.0, 8.0]),
}

_profiler = None


def profiler():
    global _profiler
    if _profiler is None:
        _profiler = DiskProfiler(RHO)
    return _profiler


def _affine(F, y, w):
    """Weighted LSQ for y ~ a F + b. Returns a, b."""
    sw = w.sum()
    mF, my = (w * F).sum() / sw, (w * y).sum() / sw
    var = (w * (F - mF) ** 2).sum()
    a = (w * (F - mF) * (y - my)).sum() / var
    return a, my - a * mF


def edge_width(y, w=None, rho=RHO):
    """10-90% width of the dot edge, a model-free blur measure used for initial guesses."""
    ok = np.isfinite(y) if w is None else (np.isfinite(y) & (w > 0))
    y, rho = y[ok], rho[ok]
    top, bg = np.median(y[rho < 8.0]), np.median(y[rho > rho[-1] - 6.0])
    u = (y - bg) / (top - bg)
    start = np.searchsorted(rho, 8.0)          # skip the noisy innermost bins
    inner = rho[start + np.argmax(u[start:] < 0.9)]
    outer = rho[start + np.argmax(u[start:] < 0.1)]
    return max(outer - inner, 0.5)


def fit_profile(y, w, R, model, fit_R=False):
    """Fit one dot profile. Returns dict with params, a, b, rms (weighted, in units of dot contrast)."""
    P = profiler()
    mtf_fn = MODELS[model][0]
    ok = np.isfinite(y) & (w > 0)
    width = edge_width(y, w)
    y, w = np.where(ok, y, 0.0).astype(np.float64), np.where(ok, w, 0.0).astype(np.float64)
    sw = np.sqrt(w)
    if model == "gaussian":
        x0 = [np.clip(width / 2.563, 0.35, 39.0)]
    else:
        # 10-90 width of a disk-blurred edge is 1.37 r; start with a modest soft edge
        x0 = [np.clip(width / 1.37, 0.2, 39.0), 0.8]
    lo, hi = [list(v) for v in BOUNDS[model]]
    if fit_R:
        x0, lo, hi = x0 + [R], lo + [0.9 * R], hi + [1.1 * R]

    def model_profile(x):
        Rx = x[-1] if fit_R else R
        th = x[:-1] if fit_R else x
        return P.disk_profile(Rx, mtf_fn(P.q, *th))

    def resid(x):
        F = model_profile(x)
        a, b = _affine(F, y, w)
        return sw * (a * F + b - y)

    starts = [x0]
    if model == "softdisk":
        # second start from the other side of the r/s trade-off
        starts.append([max(0.05, 0.3 * x0[0]), np.clip(width / 2.563, 0.35, 7.5)] + x0[2:])
    best = None
    for s0 in starts:
        sol = least_squares(resid, s0, bounds=(lo, hi), x_scale=np.maximum(np.abs(s0), 0.5),
                            xtol=1e-6, ftol=1e-10, max_nfev=80)
        if best is None or sol.cost < best.cost:
            best = sol
    F = model_profile(best.x)
    a, b = _affine(F, y, w)
    rms = np.sqrt((w * (a * F + b - y) ** 2).sum() / w.sum())
    out = {"params": np.array(best.x[:-1] if fit_R else best.x), "a": a, "b": b, "rms": rms / abs(a)}
    if fit_R:
        out["R"] = best.x[-1]
    return out


def model_profile(R, model, params, a=1.0, b=0.0):
    P = profiler()
    return b + a * P.disk_profile(R, MODELS[model][0](P.q, *params))


def fit_radius_tied(y, w, R, s_of_r, r_max=30.0):
    """Disk radius of one profile when the soft edge is tied to the radius by s = s_of_r(r).

    With s free, radius and soft edge trade off against each other near focus
    and r is not identifiable below about 3 px. Tying s to r with the global
    edge law leaves a single well-posed parameter per profile.
    Returns (r, rms).
    """
    from scipy.optimize import minimize_scalar

    P = profiler()
    ok = np.isfinite(y) & (w > 0)
    y = np.where(ok, y, 0.0).astype(np.float64)
    w = np.where(ok, w, 0.0).astype(np.float64)

    def cost(r):
        F = P.disk_profile(R, MODELS["softdisk"][0](P.q, r, s_of_r(r)))
        a, b = _affine(F, y, w)
        return (w * (a * F + b - y) ** 2).sum() / w.sum() / a ** 2

    # coarse scan to bracket the minimum, then a bounded refinement
    grid = np.linspace(0.0, r_max, 61)
    c = np.array([cost(r) for r in grid])
    i = int(np.argmin(c))
    res = minimize_scalar(cost, bounds=(grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]), method="bounded",
                          options={"xatol": 1e-4})
    return float(res.x), float(np.sqrt(res.fun))

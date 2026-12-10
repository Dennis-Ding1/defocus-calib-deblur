"""Thin-lens blur model: PSF as a function of object distance and lens position.

    defocus     D(z, L) = 1/z - (a + b L)                 [dioptres]
    blur scale  A(L) = A / (1 - f (a + b L))              [px per dioptre]
    blur size   r = A(L) (1 + kf * rho^2) |D|             [px]
    soft edge   s = sqrt(s0^2 + (c r)^2 + (kt pm)^2)      [px]

  kind = "softdisk":  PSF = disk(r) (*) Gaussian(s)
  kind = "gaussian":  PSF = Gaussian(sigma),  sigma = sqrt(s0^2 + r^2)

a, b map the iOS lens position L to the focus distance in dioptres. For a thin
lens the blur scale is f v / (2 N p) with v the lens-to-sensor distance, and
1/f = 1/zf + 1/v gives v = f / (1 - f/zf): the scale is A = f^2 / (2 N p) when
focused at infinity and grows as the focus comes closer. Only the focal length
f (f_mm, from EXIF) is known beforehand; A is fitted. f_mm = 0 gives the
simpler model with a constant blur scale (the comparison in Sec. 5.1 of the
report). s0 is the blur left at best focus, c lets the disk edge soften in
proportion to its size, and kf scales the blur with normalised field radius
rho. Setting s0 = c = kf = 0 with kind="gaussian" gives the three-parameter
textbook model (sigma = A |D|).

kt describes the calibration target, not the lens: the dots are drawn on a
monitor whose pixels have image-space pitch pm (px), so their edges are soft
by an amount proportional to pm. Fitting kt separates that from the residual
blur s0 of the lens itself; for a real scene pm = 0 and the term vanishes.
"""
from dataclasses import asdict, dataclass, replace

import numpy as np
from scipy.optimize import least_squares

from . import config as C
from . import psfmodel
from .fit import _affine, profiler

PARAM_NAMES = ("A", "a", "b", "s0", "c", "kf", "kt")
SIGMA_FLOOR = 0.3   # px; numerical floor for any Gaussian width


@dataclass(frozen=True)
class LensModel:
    kind: str = "softdisk"
    A: float = 2.0
    a: float = 12.0
    b: float = -15.0
    s0: float = 0.0
    c: float = 0.0
    kf: float = 0.0
    kt: float = 0.0
    f_mm: float = C.FOCAL_MM     # focal length; 0 = constant blur scale

    def scale(self, L):
        """Blur scale A(L) in px per dioptre."""
        p = np.clip(self.a + self.b * np.asarray(L, dtype=float), -100.0, 150.0)     # 1/zf; clipped for the fit only
        return self.A / (1.0 - self.f_mm * p / 1000.0)

    def defocus(self, z_mm, L):
        return 1000.0 / np.asarray(z_mm, dtype=float) - (self.a + self.b * np.asarray(L, dtype=float))

    def blur_radius(self, z_mm, L, rho=0.0):
        return self.scale(L) * (1.0 + self.kf * np.asarray(rho, dtype=float) ** 2) * np.abs(self.defocus(z_mm, L))

    def psf_params(self, z_mm, L, rho=0.0, pm=0.0):
        """Parameters of the PSF model (psfmodel.MODELS[kind]) at one setting.

        pm is the image-space pixel pitch of a monitor target (0 for a real scene).
        """
        r = float(self.blur_radius(z_mm, L, rho))
        t = self.kt * pm
        if self.kind == "gaussian":
            return (max(np.sqrt(self.s0 ** 2 + r ** 2 + t ** 2), SIGMA_FLOOR),)
        return (r, max(np.sqrt(self.s0 ** 2 + (self.c * r) ** 2 + t ** 2), SIGMA_FLOOR))

    def mtf(self, q, z_mm, L, rho=0.0, pm=0.0):
        return psfmodel.MODELS[self.kind][0](q, *self.psf_params(z_mm, L, rho, pm))

    def kernel(self, z_mm, L, rho=0.0, half=None):
        return psfmodel.kernel(self.kind, self.psf_params(z_mm, L, rho), half)

    def depth_mm(self, r, L, side):
        """Invert the model: object distance for blur radius r at lens position L.

        side = +1 for objects nearer than the focus distance, -1 for farther.
        """
        return 1000.0 / (self.a + self.b * L + side * r / self.scale(L))

    def to_dict(self):
        return asdict(self)


@dataclass
class Capture:
    """One calibration observation: a dot edge profile at a known setting."""
    z_mm: float
    L: float
    rho: float          # normalised field radius of the dots that were averaged
    y: np.ndarray       # profile on fit.RHO
    w: np.ndarray       # weights (pixel counts per bin)
    R: float            # dot radius in px
    tag: tuple = ()     # free-form identifier, e.g. (distance folder, lens index, zone)
    pm: float = 0.0     # image-space pixel pitch of the monitor showing the dots, px


def predict_profile(model, cap):
    """Model profile for a capture with its gain and offset fitted. Returns (profile, rms)."""
    P = profiler()
    F = P.disk_profile(cap.R, model.mtf(P.q, cap.z_mm, cap.L, cap.rho, cap.pm))
    ok = np.isfinite(cap.y) & (cap.w > 0)
    w = np.where(ok, cap.w, 0.0)
    y = np.where(ok, cap.y, 0.0)
    g, o = _affine(F, y, w)
    fit = g * F + o
    rms = np.sqrt((w * (fit - y) ** 2).sum() / w.sum()) / abs(g)
    return fit, rms


def fit_model(captures, kind, free, init, prior=None, starts=None):
    """Least-squares fit of the lens model to a set of captures.

    free: names of the parameters to optimise; the others stay at their value
    in `init` (a LensModel). Every capture contributes its profile residual
    with weights normalised to unit sum, so captures count equally.
    prior: optional dict name -> (mean, sigma) adding Gaussian penalty terms.
    starts: optional list of dicts overriding the initial values, for
    multi-start; the lowest-cost solution is returned.
    Returns (model, cost).
    """
    P = profiler()
    prep = []
    for cap in captures:
        ok = np.isfinite(cap.y) & (cap.w > 0)
        w = np.where(ok, cap.w, 0.0).astype(float)
        prep.append((cap, np.where(ok, cap.y, 0.0).astype(float), w / w.sum()))
    lo = {"A": 0.2, "a": -5.0, "b": -60.0, "s0": 0.0, "c": 0.0, "kf": -1.0, "kt": 0.0}
    hi = {"A": 20.0, "a": 40.0, "b": 60.0, "s0": 6.0, "c": 0.6, "kf": 3.0, "kt": 5.0}
    scale = {"A": 1.0, "a": 1.0, "b": 5.0, "s0": 0.5, "c": 0.05, "kf": 0.2, "kt": 0.5}
    base = replace(init, kind=kind)

    def build(x):
        return replace(base, **dict(zip(free, x)))

    def resid(x):
        m = build(x)
        out = []
        for cap, y, w in prep:
            F = P.disk_profile(cap.R, m.mtf(P.q, cap.z_mm, cap.L, cap.rho, cap.pm))
            g, o = _affine(F, y, w)
            out.append(np.sqrt(w) * (g * F + o - y))
        res = np.concatenate(out) / np.sqrt(len(prep))
        if prior:
            res = np.concatenate([res, [(getattr(m, n) - mu) / sd for n, (mu, sd) in prior.items()]])
        return res

    best = None
    for st in (starts or [{}]):
        x0 = [np.clip(st.get(n, getattr(base, n)), lo[n] + 1e-6, hi[n] - 1e-6) for n in free]
        sol = least_squares(resid, x0, bounds=([lo[n] for n in free], [hi[n] for n in free]),
                            x_scale=[scale[n] for n in free], xtol=1e-7, ftol=1e-9, max_nfev=200)
        if best is None or sol.cost < best.cost:
            best = sol
    return build(best.x), float(np.sqrt(2.0 * best.cost))


def fit_free_dioptres(captures, group, base, free=("A", "s0", "c")):
    """Fit the model with the object dioptre of every capture group left free.

    group: integer group id per capture (one per distance folder). The focus
    map (a, b) stays at its value in `base`, so each group's dioptre is
    equivalent to a free best-focus lens position for that distance. Comparing
    the fitted dioptres with independently measured distances tests the thin-
    lens focus map without assuming it.
    Returns (model, dioptres per group, cost).
    """
    P = profiler()
    group = np.asarray(group)
    n_g = group.max() + 1
    prep = []
    for cap in captures:
        ok = np.isfinite(cap.y) & (cap.w > 0)
        w = np.where(ok, cap.w, 0.0).astype(float)
        prep.append((cap, np.where(ok, cap.y, 0.0).astype(float), w / w.sum()))
    d0 = np.array([np.mean([1000.0 / c.z_mm for c, g in zip(captures, group) if g == i]) for i in range(n_g)])
    x0 = np.concatenate([[getattr(base, n) for n in free], d0])
    scale = np.concatenate([[{"A": 1.0, "s0": 0.5, "c": 0.05, "kt": 0.5}[n] for n in free], np.full(n_g, 0.5)])

    def resid(x):
        m = replace(base, **dict(zip(free, x[:len(free)])))
        dpt = x[len(free):]
        out = []
        for (cap, y, w), g in zip(prep, group):
            F = P.disk_profile(cap.R, m.mtf(P.q, 1000.0 / dpt[g], cap.L, cap.rho, cap.pm))
            gain, off = _affine(F, y, w)
            out.append(np.sqrt(w) * (gain * F + off - y))
        return np.concatenate(out) / np.sqrt(len(prep))

    sol = least_squares(resid, x0, x_scale=scale, xtol=1e-7, ftol=1e-9, max_nfev=300)
    m = replace(base, **dict(zip(free, sol.x[:len(free)])))
    return m, sol.x[len(free):], float(np.sqrt(2.0 * sol.cost))

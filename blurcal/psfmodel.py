"""Parametric PSF models and the forward model of a blurred calibration dot.

All PSFs here are radially symmetric and described by their transfer function
K(q) (q in cycles per pixel), which makes two things cheap and exact:

* the radial profile of a disk of radius R blurred by the PSF,
      F(rho) = 2 pi R * integral_0^inf J1(2 pi R q) K(q) J0(2 pi q rho) dq,
  which is what a photographed calibration dot looks like, and
* the PSF itself, h(rho) = 2 pi * integral_0^inf K(q) J0(2 pi q rho) q dq,
  sampled on the pixel grid to give a deconvolution kernel.

Models
------
gaussian(sigma)      K = exp(-2 pi^2 sigma^2 q^2)
softdisk(r, s)       K = jinc(2 pi r q) * exp(-2 pi^2 s^2 q^2)
                     a uniform defocus disk of radius r, blurred by a Gaussian
                     of width s (diffraction, aberrations, pixel aperture).
"""
import numpy as np
from scipy.special import j0, j1


def jinc(x):
    """2 J1(x) / x, the transfer function of a unit-area disk (1 at x = 0)."""
    x = np.asarray(x, dtype=np.float64)
    out = np.ones_like(x)
    nz = np.abs(x) > 1e-6
    out[nz] = 2.0 * j1(x[nz]) / x[nz]
    return out


def mtf_gaussian(q, sigma):
    return np.exp(-2.0 * np.pi ** 2 * sigma ** 2 * q ** 2)


def mtf_softdisk(q, r, s):
    return jinc(2.0 * np.pi * r * q) * mtf_gaussian(q, s)


MODELS = {
    "gaussian": (mtf_gaussian, ("sigma",)),
    "softdisk": (mtf_softdisk, ("r", "s")),
}


class DiskProfiler:
    """Radial profiles of blurred disks on a fixed radius grid.

    The Hankel integrals are evaluated with the midpoint rule on a fixed q
    grid; the J0 matrix is built once, so each profile is one matrix-vector
    product. q_max = 3.2 cycles/px is enough for any PSF at least as wide as a
    Gaussian of sigma = 0.3 px, the lower bound used in every fit.
    """

    def __init__(self, rho, q_max=3.2, dq=5e-4):
        self.rho = np.asarray(rho, dtype=np.float64)
        self.q = (np.arange(int(round(q_max / dq))) + 0.5) * dq
        self.dq = dq
        self._J0 = j0(2.0 * np.pi * np.outer(self.rho, self.q))

    def disk_profile(self, R, mtf):
        """Profile of a unit-height disk of radius R blurred by transfer function mtf(q)."""
        g = (2.0 * np.pi * R * self.dq) * j1(2.0 * np.pi * R * self.q) * mtf
        return self._J0 @ g

    def psf_profile(self, mtf):
        """Radial profile h(rho) of the PSF itself (unit volume)."""
        return self._J0 @ ((2.0 * np.pi * self.dq) * self.q * mtf)

    def mtf(self, model, *params):
        return MODELS[model][0](self.q, *params)


_KERNEL_CACHE = {}


def _kernel_profiler(half):
    if half not in _KERNEL_CACHE:
        yy, xx = np.mgrid[-half:half + 1, -half:half + 1]
        rr = np.hypot(xx, yy)
        radii, inv = np.unique(np.round(rr.ravel(), 9), return_inverse=True)
        _KERNEL_CACHE[half] = (DiskProfiler(radii), inv, rr.shape)
    return _KERNEL_CACHE[half]


def kernel(model, params, half=None, support_tol=1e-4):
    """Discrete PSF kernel: the model PSF sampled at pixel centres, unit sum.

    half is the kernel half-width (size 2*half+1). By default it is chosen so
    the kernel holds all but a negligible part of the PSF's energy.
    """
    if model == "gaussian":
        extent = 4.0 * params[0]
    else:
        extent = params[0] + 4.0 * params[1]
    if half is None:
        half = max(3, int(np.ceil(extent)) + 1)
    prof, inv, shape = _kernel_profiler(half)
    k = prof.psf_profile(prof.mtf(model, *params))[inv].reshape(shape)
    k = np.clip(k, 0.0, None)
    k[k < support_tol * k.max()] = 0.0
    return k / k.sum()


def kernel_radius_of_gyration(k):
    """RMS radius of a kernel about its centroid, a model-free size measure."""
    h, w = k.shape
    yy, xx = np.mgrid[:h, :w]
    s = k.sum()
    cx, cy = (k * xx).sum() / s, (k * yy).sum() / s
    return np.sqrt((k * ((xx - cx) ** 2 + (yy - cy) ** 2)).sum() / s)

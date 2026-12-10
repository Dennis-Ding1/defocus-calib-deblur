"""Non-parametric PSF estimation from a dot edge profile.

The PSF is a radially symmetric function h(rho) given by its values at nodes
spaced `step` pixels apart, linearly interpolated, with no shape assumed. A
blurred dot's radial profile is linear in the node values,

    y(rho) = b + sum_j h_j * B_j(rho),   B_j = disk_R (*) phi_j,

where phi_j is the ring-shaped hat function of node j, so h is found by
non-negative least squares with a small curvature penalty. This is the
"measured PSF" that the parametric models are compared against, in the spirit
of calibrated-target PSF estimation (Joshi et al., CVPR 2008).
"""
import numpy as np
from scipy.optimize import nnls
from scipy.special import j0

from .fit import RHO, edge_width, profiler


class RadialPSF:
    """Radial PSF estimator with hat basis functions on [0, rmax]."""

    def __init__(self, rmax=26.0, step=0.5):
        self.step = step
        self.nodes = np.arange(0.0, rmax + step / 2, step)
        P = profiler()
        # Transfer function of every ring basis function, by direct quadrature:
        # K_j(q) = 2 pi * integral phi_j(rho) J0(2 pi q rho) rho d rho.
        d = step / 40.0
        rf = (np.arange(int(round((rmax + step) / d))) + 0.5) * d
        phi = np.clip(1.0 - np.abs(rf[None, :] - self.nodes[:, None]) / step, 0.0, None)
        wr = 2.0 * np.pi * rf * d
        self.volume = phi @ wr                         # integral of each basis function
        self.K = np.empty((len(self.nodes), len(P.q)))
        for s in range(0, len(P.q), 800):              # chunk to bound memory
            J = j0(2.0 * np.pi * np.outer(P.q[s:s + 800], rf))
            self.K[:, s:s + 800] = (phi * wr) @ J.T
        # Second-difference operator for the curvature penalty; the node beyond
        # the last one is zero, which also pulls the tail to zero smoothly.
        n = len(self.nodes)
        D = np.zeros((n, n))
        for i in range(n):
            D[i, i] = -2.0
            if i > 0:
                D[i, i - 1] = 1.0
            if i < n - 1:
                D[i, i + 1] = 1.0
        D[0, 1] = 2.0                                  # even symmetry at rho = 0
        self.D = D

    def design(self, R, base_mtf=None):
        """Matrix B (n_rho, n_nodes): profile of the disk blurred by each basis function."""
        P = profiler()
        base = 1.0 if base_mtf is None else base_mtf
        g = (2.0 * np.pi * R * P.dq) * _j1(2.0 * np.pi * R * P.q) * base
        return P._J0 @ (self.K * g).T

    def fit(self, y, w, R, lam=None, base_mtf=None):
        """Estimate h from one profile.

        lam weighs the curvature penalty relative to the (normalised) data
        term. A PSF of radius r has values ~ 1/r^2 and curvature ~ 1/r^4, so
        the weight that balances noise against smoothing grows steeply with
        blur size; by default it is set from the measured edge width as
        0.1 * (r_eq / 4)^3, which a synthetic study found near-optimal from
        r_eq = 2 to 18 px. base_mtf, if given, is the transfer function of
        blur already present in the sharp reference (used to estimate blur
        relative to the in-focus image). Returns dict(h, gain, offset, rms, profile).
        """
        if lam is None:
            r_eq = edge_width(y, w) / 1.37
            lam = 0.1 * (max(r_eq, 1.5) / 4.0) ** 3
        ok = np.isfinite(y) & (w > 0)
        y = np.where(ok, y, 0.0).astype(np.float64)
        w = np.where(ok, w, 0.0).astype(np.float64)
        w = w / w.sum()
        B = self.design(R, base_mtf)
        sw = np.sqrt(w)[:, None]
        n = len(self.nodes)
        A = np.vstack([np.hstack([sw * B, sw, -sw]),
                       np.hstack([np.sqrt(lam) * self.D, np.zeros((n, 2))])])
        rhs = np.concatenate([sw[:, 0] * y, np.zeros(n)])
        x, _ = nnls(A, rhs, maxiter=20 * A.shape[1])
        hp, b = x[:n], x[n] - x[n + 1]
        gain = hp @ self.volume
        fit = B @ hp + b
        rms = np.sqrt((w * (fit - y) ** 2).sum()) / gain
        return {"h": hp / gain, "gain": gain, "offset": b, "rms": rms, "profile": fit}

    def kernel(self, h, half=None):
        """Discrete kernel from node values: h sampled at pixel centres, unit sum."""
        if half is None:
            nz = np.nonzero(h > 1e-4 * h.max())[0]
            half = int(np.ceil(self.nodes[nz[-1]])) + 1 if len(nz) else 3
        yy, xx = np.mgrid[-half:half + 1, -half:half + 1]
        k = np.interp(np.hypot(xx, yy), self.nodes, h, right=0.0)
        return k / k.sum()

    def model_values(self, model, params):
        """Node values of a parametric PSF, for comparing shapes on the same grid."""
        from .psfmodel import MODELS
        prof = _node_profiler(self.nodes)
        return prof.psf_profile(MODELS[model][0](prof.q, *params))


_NODE_PROF = {}


def _node_profiler(nodes):
    from .psfmodel import DiskProfiler
    key = (len(nodes), float(nodes[-1]))
    if key not in _NODE_PROF:
        _NODE_PROF[key] = DiskProfiler(nodes)
    return _NODE_PROF[key]


def _j1(x):
    from scipy.special import j1
    return j1(x)


def psf_distance(h1, h2, nodes):
    """Relative L2 distance between two radial PSFs, integrated over the plane."""
    wr = nodes.copy()
    wr[0] = nodes[1] / 4.0                     # area weight of the central node
    num = np.sqrt((wr * (h1 - h2) ** 2).sum())
    return num / np.sqrt((wr * h2 ** 2).sum())

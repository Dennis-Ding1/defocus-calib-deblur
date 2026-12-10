"""Geometric alignment between captures taken at different lens positions.

Moving the lens changes the magnification (focus breathing), so two captures
of the same pattern differ by an isotropic scale about the optical centre.
The dot-grid captures taken at the same two lens positions give that
transform directly from their matched dot centres.
"""
import cv2
import numpy as np
from skimage.registration import phase_cross_correlation


def similarity_from_points(src, dst):
    """Least-squares isotropic scale + translation mapping src points to dst.

    src, dst: (N, 2) arrays of (x, y), NaN rows ignored.
    Returns (scale, t, rms_residual_px, n_points).
    """
    ok = np.isfinite(src).all(axis=1) & np.isfinite(dst).all(axis=1)
    p, q = src[ok], dst[ok]
    pm, qm = p.mean(axis=0), q.mean(axis=0)
    s = ((p - pm) * (q - qm)).sum() / ((p - pm) ** 2).sum()
    t = qm - s * pm
    rms = np.sqrt(np.mean(np.sum((s * p + t - q) ** 2, axis=1)))
    return float(s), t, float(rms), int(ok.sum())


def warp_to(img, scale, t, out_shape):
    """Resample img so that a point x of img lands at scale * x + t (Lanczos interpolation)."""
    M = np.array([[scale, 0.0, t[0]], [0.0, scale, t[1]]], dtype=np.float64)
    return cv2.warpAffine(img.astype(np.float32), M, (out_shape[1], out_shape[0]),
                          flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT)


def subpixel_shift(ref, img, upsample=20):
    """Shift (dy, dx) to apply to img so that it registers with ref."""
    shift, _, _ = phase_cross_correlation(ref, img, upsample_factor=upsample)
    return shift


def apply_shift(img, shift):
    """Translate img by shift = (dy, dx) pixels (Lanczos interpolation, reflected border)."""
    M = np.array([[1.0, 0.0, shift[1]], [0.0, 1.0, shift[0]]], dtype=np.float64)
    return cv2.warpAffine(img.astype(np.float32), M, (img.shape[1], img.shape[0]),
                          flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT)


def affine_intensity(img, ref):
    """Gain and offset that best map img onto ref in the least-squares sense."""
    x, y = img.ravel().astype(np.float64), ref.ravel().astype(np.float64)
    g = np.cov(x, y, bias=True)[0, 1] / np.var(x)
    return g, y.mean() - g * x.mean()

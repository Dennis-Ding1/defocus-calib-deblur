"""Dot-grid detection and per-dot radial profiles.

The calibration target is a 9 x 12 grid of bright disks on black (about 45 px
radius, 170 px pitch in half-res green pixels). Each disk's blurred edge is an
edge-spread measurement in every direction, which is what the PSF fits use.
"""
import numpy as np
from scipy import ndimage as ndi

from . import config as C


def detect_dots(img):
    """Find the fully visible dots of a (flat-field normalised) dot-grid image.

    Returns (pts, gi, gj, pitch): blob centres (N, 2) as (x, y), their integer
    row/column indices relative to the top-left detected dot, and the pitch.
    """
    # Smooth so a blurred or textured (moire) dot is still one blob, and
    # threshold against a wide local mean so vignetting does not drop the
    # dim dots near the frame edge. Dots cover ~20% of the area, so twice
    # the local mean sits near the half-height of a dot.
    sm = ndi.gaussian_filter(img, 6.0)
    local = ndi.gaussian_filter(img, 120.0)
    mask = sm > 2.0 * local
    lab, n = ndi.label(mask)
    if n == 0:
        raise RuntimeError("no dots found")
    area = ndi.sum(mask, lab, np.arange(1, n + 1))
    med = np.median(area)
    h, w = img.shape
    pts = []
    for i, sl in enumerate(ndi.find_objects(lab)):
        if not (0.6 * med < area[i] < 1.5 * med):
            continue  # partial dots at the border or merged blobs
        if sl[0].start <= 1 or sl[1].start <= 1 or sl[0].stop >= h - 1 or sl[1].stop >= w - 1:
            continue
        cy, cx = ndi.center_of_mass(mask, lab, i + 1)
        pts.append((cx, cy))
    pts = np.array(pts)
    if len(pts) < 20:
        raise RuntimeError(f"only {len(pts)} dots found")
    d = np.linalg.norm(pts[:, None] - pts[None], axis=-1)
    np.fill_diagonal(d, np.inf)
    pitch = np.median(d.min(axis=1))
    # Lattice phase from the circular mean of the positions modulo the pitch.
    ph = lambda v: np.angle(np.mean(np.exp(2j * np.pi * v / pitch))) / (2 * np.pi) * pitch
    gi = np.rint((pts[:, 1] - ph(pts[:, 1])) / pitch).astype(int)
    gj = np.rint((pts[:, 0] - ph(pts[:, 0])) / pitch).astype(int)
    return pts, gi - gi.min(), gj - gj.min(), pitch


def anchor_offset(pts, gi, gj, pitch, rows=C.GRID_ROWS, cols=C.GRID_COLS, shape=(C.H, C.W)):
    """Place a detected block inside the full rows x cols pattern.

    When the pattern overfills the frame, border rows or columns are cut off
    and the block is smaller than the pattern. The right placement is the one
    under which every pattern dot that should be fully visible was detected.
    """
    nr, nc = gi.max() + 1, gj.max() + 1
    if nr > rows or nc > cols:
        raise RuntimeError(f"detected block {nr} x {nc} exceeds the pattern")
    # Affine map from block index to image position.
    A = np.column_stack([gj, gi, np.ones(len(gi))])
    coef, *_ = np.linalg.lstsq(A, pts, rcond=None)
    found = np.zeros((nr, nc), bool)
    found[gi, gj] = True
    rad = 0.25 * pitch + 3.0
    best = None
    for oi in range(rows - nr + 1):
        for oj in range(cols - nc + 1):
            miss = 0
            for i in range(rows):
                for j in range(cols):
                    bi, bj = i - oi, j - oj
                    if 0 <= bi < nr and 0 <= bj < nc and found[bi, bj]:
                        continue
                    x, y = np.array([bj, bi, 1.0]) @ coef
                    if rad < x < shape[1] - 1 - rad and rad < y < shape[0] - 1 - rad:
                        miss += 1  # should have been seen but was not
            if best is None or miss < best[0]:
                best = (miss, oi, oj)
    return best[1], best[2]


def assemble_grid(pts, gi, gj, offset, rows=C.GRID_ROWS, cols=C.GRID_COLS):
    """Centres as a (rows, cols, 2) array, NaN where a dot was not detected."""
    centres = np.full((rows, cols, 2), np.nan)
    i, j = gi + offset[0], gj + offset[1]
    ok = (i >= 0) & (i < rows) & (j >= 0) & (j < cols)
    centres[i[ok], j[ok]] = pts[ok]
    return centres


def match_offset(pts, gi, gj, pitch, ref_centres, ref_pitch, rows=C.GRID_ROWS, cols=C.GRID_COLS):
    """Index offset that makes a block agree with an already indexed reference frame.

    Focus breathing rescales the grid about the image centre, so the reference
    centres are rescaled by the pitch ratio before comparing positions.
    """
    c0 = np.array([(C.W - 1) / 2.0, (C.H - 1) / 2.0])
    pred = c0 + (ref_centres - c0) * (pitch / ref_pitch)
    nr, nc = gi.max() + 1, gj.max() + 1
    best = None
    for oi in range(-2, rows - nr + 3):
        for oj in range(-2, cols - nc + 3):
            i, j = gi + oi, gj + oj
            ok = (i >= 0) & (i < rows) & (j >= 0) & (j < cols)
            if ok.sum() < 0.5 * len(gi):
                continue
            dist = np.linalg.norm(pts[ok] - pred[i[ok], j[ok]], axis=-1)
            dist = dist[np.isfinite(dist)]
            if len(dist) < 0.3 * len(gi):
                continue
            cost = np.median(dist)
            if best is None or cost < best[0]:
                best = (cost, oi, oj)
    if best is None or best[0] > 0.3 * pitch:
        raise RuntimeError(f"could not match grid to reference (best {best})")
    return best[1], best[2]


def refine_centres(img, centres, pitch, bg_ring=(0.40, 0.48)):
    """Sub-pixel centroid of each dot after removing its local background.

    The background level is the median over an annulus between the dots; the
    centroid is taken inside a disk of radius 0.40 * pitch, which contains the
    whole blurred dot for every blur in this dataset.
    """
    out = centres.copy()
    half = int(np.ceil(0.5 * pitch))
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1]
    h, w = img.shape
    for (i, j), _ in np.ndenumerate(centres[..., 0]):
        cx, cy = centres[i, j]
        if not np.isfinite(cx):
            continue
        for _ in range(3):
            ix, iy = int(round(cx)), int(round(cy))
            if ix - half < 0 or iy - half < 0 or ix + half >= w or iy + half >= h:
                cx = np.nan
                break
            crop = img[iy - half:iy + half + 1, ix - half:ix + half + 1]
            rr = np.hypot(xx - (cx - ix), yy - (cy - iy))
            ring = (rr > bg_ring[0] * pitch) & (rr < bg_ring[1] * pitch)
            wgt = np.where(rr < bg_ring[0] * pitch, crop - np.median(crop[ring]), 0.0)
            s = wgt.sum()
            cx, cy = ix + (wgt * xx).sum() / s, iy + (wgt * yy).sum() / s
        out[i, j] = (cx, cy) if np.isfinite(cx) else (np.nan, np.nan)
    return out


def grid_pitch(centres):
    """Mean spacing between horizontally and vertically adjacent dot centres."""
    dx = np.linalg.norm(np.diff(centres, axis=1), axis=-1)
    dy = np.linalg.norm(np.diff(centres, axis=0), axis=-1)
    return np.nanmean(dx), np.nanmean(dy)


def radial_profile(img, cx, cy, rmax, dr=0.25, sector=None, axis_angle=0.0):
    """Azimuthally averaged profile around (cx, cy), binned at dr pixels.

    Sub-pixel centring plus fine binning super-resolves the edge the way the
    slanted-edge method does. With sector=(lo, hi) only pixels whose angle from
    axis_angle lies within [lo, hi) radians (folded onto [0, pi/2]) are used,
    which separates the radial and tangential blur directions off-axis.
    Returns bin centres, mean value, and pixel counts.
    """
    half = int(np.ceil(rmax)) + 1
    ix, iy = int(round(cx)), int(round(cy))
    crop = img[iy - half:iy + half + 1, ix - half:ix + half + 1]
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1]
    dxp, dyp = xx - (cx - ix), yy - (cy - iy)
    rr = np.hypot(dxp, dyp)
    keep = rr < rmax
    if sector is not None:
        ang = np.arctan2(dyp, dxp) - axis_angle
        fold = np.abs(np.arctan(np.tan(ang)))  # angle to the axis line, in [0, pi/2]
        keep &= (fold >= sector[0]) & (fold < sector[1])
    nb = int(round(rmax / dr))
    b = np.minimum((rr[keep] / dr).astype(int), nb - 1)
    cnt = np.bincount(b, minlength=nb)
    val = np.bincount(b, weights=crop[keep], minlength=nb) / np.maximum(cnt, 1)
    return (np.arange(nb) + 0.5) * dr, val, cnt


def field_position(centres):
    """Normalised field radius of each dot: 0 at the frame centre, 1 at the corner."""
    c = np.array([(C.W - 1) / 2.0, (C.H - 1) / 2.0])
    return np.linalg.norm(centres - c, axis=-1) / np.linalg.norm(c)

"""Object distance from the monitor's pixel grid (a "moire ruler").

The release does not document the monitor distance of each capture folder.
It can be recovered from the data: when the white frame is in focus the lens
resolves the monitor's pixel grid, whose spatial frequency F in the image
(cycles per sensor pixel) gives the magnification m = p_sensor / (F * p_monitor)
and, for an in-focus thin lens, the object distance  z = f (1 + 1/m).

The raw Bayer mosaic, with its four colour planes equalised, samples the grid
at the full sensor pitch, so F is seen directly when F < 0.5 and folded to
1 - F when F > 0.5. The fold is resolved with focus breathing: stepping the
lens position changes the magnification by a known ratio (from the dot pitch),
which moves a direct peak and a folded peak in opposite directions.
"""
import numpy as np
import rawpy

from . import config as C

FOCAL_MM = 4.2            # EXIF focal length of the iPhone 12 Pro wide camera
SENSOR_PITCH_MM = 1.4e-3  # full-resolution photosite pitch
# The captures used a 32-inch 4K monitor (Lin et al., supplement). A 32.0-inch
# 3840 x 2160 panel has a 0.1845 mm pixel pitch. With this value the recovered
# distances step by ~20 and ~10 mm, as a motorised stage would, and the nearest
# is 20.3 cm from the sensor against 20.5 cm reported in the paper. A 31.5-inch
# panel (0.1816 mm) would scale every distance by 0.984.
MONITOR_PITCH_MM = 0.1845


def mosaic_crop(path, n=1024):
    """Centre n x n crop of the raw mosaic with the four CFA planes equalised, mean removed."""
    with rawpy.imread(str(path)) as raw:
        im = raw.raw_image.astype(np.float64) - C.BLACK_LEVEL
    h, w = im.shape
    y0, x0 = (h - n) // 2 // 2 * 2, (w - n) // 2 // 2 * 2
    c = im[y0:y0 + n, x0:x0 + n].copy()
    for r in range(2):
        for q in range(2):
            c[r::2, q::2] /= c[r::2, q::2].mean()
    return c - 1.0


def grid_peak(crop, axis, band=(0.30, 0.5), cross=0.03):
    """Strongest spectral peak of the monitor grid along one image axis.

    axis=0 looks for a vertical frequency (0, a), axis=1 for a horizontal one.
    Returns (a, cross_freq, snr): peak frequency along the axis in cycles/px
    (folded into [0, 0.5]), the small cross-axis component caused by monitor
    rotation, and the peak height over the median spectrum level.
    """
    n = crop.shape[0]
    win = np.hanning(n)
    cw = crop * np.outer(win, win)
    F = np.abs(np.fft.fft2(cw))
    f = np.fft.fftfreq(n)
    along = (np.abs(f) >= band[0]) & (np.abs(f) <= band[1]) & (f > 0)
    acr = np.abs(f) <= cross
    sub = F[np.ix_(along, acr)] if axis == 0 else F[np.ix_(acr, along)].T
    ia, ic = np.unravel_index(np.argmax(sub), sub.shape)
    fa0, fc0 = f[along][ia], f[acr][ic]
    snr = sub[ia, ic] / np.median(F)
    # Refine on a fine DTFT grid around the coarse peak, then a parabola through the top.
    x = np.arange(n)
    step = 1.0 / n / 16
    fa = fa0 + np.arange(-20, 21) * step
    fc = fc0 + np.arange(-20, 21) * step
    Ea = np.exp(-2j * np.pi * np.outer(fa, x))
    Ec = np.exp(-2j * np.pi * np.outer(fc, x))
    S = np.abs(Ea @ cw @ Ec.T) if axis == 0 else np.abs(Ec @ cw @ Ea.T).T
    ja, jc = np.unravel_index(np.argmax(S), S.shape)

    def parab(v, j):
        if j == 0 or j == len(v) - 1:
            return 0.0
        d = v[j - 1] - 2 * v[j] + v[j + 1]
        return 0.0 if d == 0 else 0.5 * (v[j - 1] - v[j + 1]) / d

    a = fa[ja] + parab(S[:, jc], ja) * step
    cx = fc[jc] + parab(S[ja, :], jc) * step
    return float(a), float(cx), float(snr)


def unfold(a_obs, mag_ratio):
    """Resolve the Nyquist fold of a tracked grid frequency.

    a_obs: folded peak frequencies at several lens positions; mag_ratio: the
    magnification at each position relative to the first (from dot pitch).
    The true frequency scales as 1 / magnification. Returns F at the first
    position and the RMS misfit of the best hypothesis and of the runner-up.
    """
    a_obs, mag_ratio = np.asarray(a_obs), np.asarray(mag_ratio)

    def cost(F0):
        F = F0 / mag_ratio
        return np.sqrt(np.mean((np.where(F <= 0.5, F, 1.0 - F) - a_obs) ** 2))

    results = []
    for F0 in (a_obs[0], 1.0 - a_obs[0]):
        grid = F0 + np.linspace(-0.004, 0.004, 801)
        c = np.array([cost(g) for g in grid])
        results.append((c.min(), grid[np.argmin(c)]))
    results.sort()
    return results[0][1], results[0][0], results[1][0]


def distance_mm(F, focal=FOCAL_MM, p_sensor=SENSOR_PITCH_MM, p_monitor=MONITOR_PITCH_MM):
    """Thin-lens object distance (from the lens) for an in-focus grid frequency F."""
    m = p_sensor / (F * p_monitor)
    return focal * (1.0 + 1.0 / m)

"""PSF kernels for the deconvolution experiments.

Two kinds of kernel are needed.

Absolute (lens-only) PSFs blur a sharp natural image in the synthetic test.
The dot edges on the monitor are themselves soft (monitor pixels), so the
measured PSF is re-estimated with that softness accounted for as a known
reference blur; model PSFs are simply evaluated with no target term.

Relative PSFs map the in-focus capture of a scene to its defocused capture, in
the real test, where the reference image is the in-focus photograph and not an
ideal sharp scene. The measured relative PSF uses the in-focus dot edge as its
reference; a model's relative PSF divides out its own prediction for the
reference capture (target softness cancels because both captures see the same
monitor).
"""
import json

import numpy as np

from . import config as C
from . import dataset, psfmodel
from .lensmodel import SIGMA_FLOOR, LensModel, fit_model
from .nonparam import RadialPSF
from .zones import ZONE_NAMES

CAL_DISTANCES = ["t4", "t6", "t8", "t10"]    # folders that calibration may use
TEST_DISTANCES = ["t5", "t7", "t9"]          # folders never seen by any calibration
REUSE_DISTANCE = "t8"                         # focal stack reused at other distances


class PSFBank:
    """Builds every PSF used in E4 and the depth-from-defocus extension."""

    def __init__(self, zone="centre"):
        self.Z = dataset.load_zones()
        self.zi = ZONE_NAMES.index(zone)
        self.est = RadialPSF()
        self.full = LensModel(**json.loads((C.RESULTS_DIR / "model_full.json").read_text()))
        self.pm = dataset.monitor_pixel_px()
        self.z_mm = self.Z["z_mm"]
        self.L = C.LENS_POSITIONS
        self.caps = {c.tag: c for c in dataset.captures(self.Z, zone)}
        self._cache = {}
        # sampled lens position closest to best focus, per distance (smallest Gaussian-fit blur)
        self.k_ref = np.nanargmin(self.Z["gauss_sigma"][:, :, self.zi, 0], axis=1)

    # ---------------------------------------------------------------- measured PSFs
    def measured(self, d, k, base_sigma):
        """Non-parametric PSF node values at (distance index d, lens index k), estimated
        against a reference that is already blurred by a Gaussian of width base_sigma."""
        key = ("np", d, k, round(float(base_sigma), 4))
        if key not in self._cache:
            c = self.caps[(d, k)]
            base = psfmodel.mtf_gaussian(psfmodel_q(), base_sigma) if base_sigma > 0 else None
            self._cache[key] = self.est.fit(c.y, c.w, c.R, base_mtf=base)["h"]
        return self._cache[key]

    def measured_lens_kernel(self, d, k):
        """Measured lens-only PSF: the target's edge softness is treated as known reference blur."""
        return self.est.kernel(self.measured(d, k, self.full.kt * self.pm[d]))

    def reference_sigma(self, d):
        """Total blur (Gaussian width) of the dot edges in the in-focus reference capture."""
        return float(self.Z["gauss_sigma"][d, self.k_ref[d], self.zi, 0])

    def measured_relative_kernel(self, d, k):
        """Measured PSF taking the in-focus capture of the same distance as the sharp reference."""
        return self.est.kernel(self.measured(d, k, self.reference_sigma(d)))

    # ---------------------------------------------------------------- model PSFs
    def model_relative_params(self, model, d, k):
        """Parameters of the model's PSF relative to its prediction for the reference capture."""
        z = self.z_mm[d]
        p = model.psf_params(z, self.L[k])
        pr = model.psf_params(z, self.L[self.k_ref[d]])
        if model.kind == "gaussian":
            return (max(np.sqrt(max(p[0] ** 2 - pr[0] ** 2, 0.0)), SIGMA_FLOOR),)
        # reference blur as a Gaussian of equal second moment: sigma_ref^2 = r_ref^2 / 4 + s_ref^2
        s_rel = np.sqrt(max(p[1] ** 2 - pr[1] ** 2 - pr[0] ** 2 / 4.0, 0.0))
        return (p[0], max(s_rel, SIGMA_FLOOR))

    def model_relative_kernel(self, model, d, k):
        return psfmodel.kernel(model.kind, self.model_relative_params(model, d, k))

    def model_lens_kernel(self, model, d, k):
        return model.kernel(self.z_mm[d], self.L[k])

    # ---------------------------------------------------------------- calibration
    def calibration_set(self, lens_idx=(0, 5, 14), folders=("t10", "t4")):
        """The designed calibration set: the nearest and farthest calibration
        distances, each photographed at the same few lens positions.

        Separating the blur scale A from the focus map needs the object
        distance to vary (two distances as far apart as possible) and the
        defocus to be large on both sides of focus (both ends of the lens
        travel, plus one position in between to fix the edge softness).
        """
        return [self.caps[(C.DISTANCES.index(f), k)] for f in folders for k in lens_idx]

    def calibrate(self, kind, captures):
        """Fit a lens model, focus map included, to the given captures, as in E3."""
        nominal = C.NOMINAL_A0
        A0 = nominal if kind == "softdisk" else 0.57 * nominal
        base = LensModel(kind=kind, A=A0, a=11.0, b=-14.0, s0=0.5, c=0.0, kt=self.full.kt)
        k = len(captures)
        free = ("A", "a", "b", "s0") if (kind == "gaussian" or k < 4) else ("A", "a", "b", "s0", "c")
        zmid = np.mean([1000.0 / c.z_mm for c in captures])
        starts = [{"b": b, "a": zmid - b * Ls} for b in (-10.0, -14.0, -20.0) for Ls in (0.4, 0.5, 0.6)]
        return fit_model(captures, kind, free, base, starts=starts)[0]


def psfmodel_q():
    from .fit import profiler
    return profiler().q

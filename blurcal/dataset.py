"""Convenience loaders for the processed calibration data."""
import json

import numpy as np

from . import config as C
from .lensmodel import Capture
from .zones import ZONE_NAMES

SELECTIONS = ["full", "radial", "tangential"]


def load_zones():
    """Zone-averaged dot profiles and per-capture fits (written by scripts/05_zone_profiles.py)."""
    return np.load(C.PROC_DIR / "zones.npz")


def load_geometry():
    """Capture distances and focus map (written by scripts/04_calibrate_geometry.py)."""
    return json.loads((C.PROC_DIR / "geometry.json").read_text())


def monitor_pixel_px():
    """Image-space pitch of one monitor pixel at each distance, in analysis (half-res) pixels."""
    geo = load_geometry()
    # the grid frequency F is in cycles per full-resolution sensor pixel
    return np.array([0.5 / geo["distances"][d]["grid_freq_at_focus"] for d in C.DISTANCES])


def captures(Z=None, zone="centre", selection="full"):
    """All captures of one zone as a list of Capture objects, tagged (distance index, lens index)."""
    Z = load_zones() if Z is None else Z
    zi, si = ZONE_NAMES.index(zone), SELECTIONS.index(selection)
    pm = monitor_pixel_px()
    out = []
    for d in range(len(C.DISTANCES)):
        for k in range(C.N_LENS):
            if not np.isfinite(Z["R"][d, k, zi, si]):
                continue
            out.append(Capture(float(Z["z_mm"][d]), float(C.LENS_POSITIONS[k]), float(Z["rho_field"][d, k, zi, si]),
                               Z["profile"][d, k, zi, si], Z["weight"][d, k, zi, si], float(Z["R"][d, k, zi, si]),
                               (d, k), float(pm[d])))
    return out

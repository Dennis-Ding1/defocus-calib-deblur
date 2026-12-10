"""Paths and dataset constants shared by every script."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
CACHE_DIR = ROOT / "data" / "cache"
PROC_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"

# Capture folders of the iphone12pro0-wide-6d release, one per monitor distance.
DISTANCES = ["t4", "t5", "t6", "t7", "t8", "t9", "t10"]

# Each folder holds 45 frames: 15 requested lens positions x 3 repeats,
# stored in order, so frame n belongs to lens-position index n // 3.
N_LENS = 15
N_REPEAT = 3
LENS_REQUESTED = np.linspace(0.0, 0.8, N_LENS)  # iOS AVCaptureDevice.lensPosition asked for
# The position the lens actually took is reported per frame and is quantised to
# 1/255; it is identical in every folder and differs from the request by up to
# 0.004 (0.06 dioptres). The focus-breathing steps follow the reported values,
# so those are used throughout.
LENS_POSITIONS = np.array([0, 15, 30, 44, 59, 73, 88, 102, 117, 132, 146, 161, 175, 190, 205]) / 255.0

# Lens data. f and N are in the EXIF of every capture; the photosite pitch (1.4 um) is
# the published one, doubled because green is averaged over 2x2 Bayer cells (see below).
FOCAL_MM = 4.2
F_NUMBER = 1.6
PIXEL_MM = 2.8e-3
# blur scale of a thin lens focused at infinity, f^2 / (2 N p), in px per dioptre
NOMINAL_A0 = FOCAL_MM ** 2 / (2.0 * F_NUMBER * PIXEL_MM) / 1000.0

BLACK_LEVEL = 2112.0   # DNG black level (14-bit container)
WHITE_LEVEL = 16383.0

# All analysis runs on the green channel at half resolution: the two green
# photosites of every 2x2 Bayer cell are averaged, giving a 2016 x 1512 image
# whose pixel pitch is twice the sensor pitch. "px" always means these pixels.
H, W = 1512, 2016
GRID_ROWS, GRID_COLS = 9, 12

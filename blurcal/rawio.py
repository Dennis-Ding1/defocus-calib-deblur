"""Raw DNG decoding and the burst-averaged green-channel cache.

A cache file data/cache/<dist>/<pattern>.npy holds a (15, 1512, 2016) uint16
array: for each lens position, the mean over the 3 repeats of the half-res
green channel, stored as raw DN x 4 (black level NOT subtracted). Use
load_stack() to get it back as float32 DN above black.
"""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rawpy

from . import config as C

_SCALE = 4.0  # uint16 storage scale: 16383 * 4 < 65536


def read_green(path):
    """Half-res green channel of one DNG, float32 raw DN (black level included)."""
    with rawpy.imread(str(path)) as raw:
        pat = raw.raw_pattern
        img = raw.raw_image.astype(np.float32)
    # Locate the two green photosites of the 2x2 cell from the CFA description
    # (colour index 1 and 3 are both green for an RGBG description).
    greens = [(r, c) for r in range(2) for c in range(2) if pat[r, c] in (1, 3)]
    assert len(greens) == 2, f"unexpected CFA pattern {pat.tolist()}"
    (r0, c0), (r1, c1) = greens
    return 0.5 * (img[r0::2, c0::2] + img[r1::2, c1::2])


def lens_positions_from_json(folder):
    """Requested and reported lens position for each of the 45 frames."""
    meta = json.loads((Path(folder) / "project.json").read_text(encoding="utf-8"))
    req = np.array([f["lens_position"] for f in meta["request"]["frame_requests"]], dtype=np.float64)
    res = np.array([f["result"]["lens_position"] for f in meta["frame_results"]], dtype=np.float64)
    names = [f["result"]["frames"][0]["filename"] for f in meta["frame_results"]]
    return req, res, names


def build_cache(dist, pattern, raw_dir=C.RAW_DIR, cache_dir=C.CACHE_DIR, workers=6, overwrite=False):
    """Average the 3 repeats per lens position and store the stack. Returns the path."""
    out = Path(cache_dir) / dist / f"{pattern}.npy"
    if out.exists() and not overwrite:
        return out
    folder = Path(raw_dir) / dist / pattern
    req, res, names = lens_positions_from_json(folder)
    assert len(names) == C.N_LENS * C.N_REPEAT, f"{folder}: {len(names)} frames"
    # Frames are stored in request order: 3 consecutive frames share a lens position.
    assert np.allclose(req.reshape(C.N_LENS, C.N_REPEAT), req[::C.N_REPEAT, None]), "unexpected frame order"
    assert np.allclose(req[::C.N_REPEAT], C.LENS_REQUESTED, atol=1e-6), "unexpected lens positions"
    assert np.allclose(res[::C.N_REPEAT], C.LENS_POSITIONS, atol=1e-6), "unexpected reported lens positions"
    paths = [folder / n for n in names]
    missing = [p.name for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{folder}: missing {missing}")
    with ThreadPoolExecutor(workers) as ex:
        frames = list(ex.map(read_green, paths))
    stack = np.stack(frames).reshape(C.N_LENS, C.N_REPEAT, C.H, C.W)
    # Per-pixel repeat spread is kept as a scalar noise estimate (median std per lens position).
    noise = np.median(stack.std(axis=1, ddof=1), axis=(1, 2))
    mean = stack.mean(axis=1)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, np.clip(np.rint(mean * _SCALE), 0, 65535).astype(np.uint16))
    np.savez(out.with_suffix(".meta.npz"), lens_requested=req[::C.N_REPEAT],
             lens_reported=res[::C.N_REPEAT], repeat_std=noise)
    return out


def load_stack(dist, pattern, cache_dir=C.CACHE_DIR, lens_idx=None):
    """Burst-averaged green stack in DN above black level, float32.

    lens_idx=None returns all 15 lens positions (15, H, W); an int returns (H, W).
    """
    arr = np.load(Path(cache_dir) / dist / f"{pattern}.npy", mmap_mode="r")
    if lens_idx is not None:
        arr = arr[lens_idx]
    return np.asarray(arr, dtype=np.float32) / _SCALE - C.BLACK_LEVEL


def load_normalized(dist, pattern, lens_idx, cache_dir=C.CACHE_DIR):
    """Radiometrically normalised capture: (pattern - black) / (white - black).

    The monitor's black and white frames, taken at the same distance and lens
    position, remove vignetting, the monitor's black glow and its brightness
    falloff, so a displayed binary pattern maps to [0, 1].
    """
    img = load_stack(dist, pattern, cache_dir, lens_idx)
    black = load_stack(dist, "black", cache_dir, lens_idx)
    white = load_stack(dist, "white", cache_dir, lens_idx)
    return (img - black) / np.maximum(white - black, 1.0)
